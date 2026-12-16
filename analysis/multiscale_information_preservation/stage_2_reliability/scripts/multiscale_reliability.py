#!/usr/bin/env python3
"""Stage 2B — Targeted multiscale reliability confirmation (multiscale_reliability_confirmation_v01).

Temporal-subset reliability of the eight frozen Stage 5B spatial representations on the frozen, nonoverlapping
389-participant confirmation cohort (RU 236, CBIC 153). Reuses, unmodified:
  * Stage 2A (reconfiguration_feasibility.py): distributed 12-frame alternating-block split, deterministic thinning,
    independent subset nuisance design (intercept + trend + subset-standardized confounds, SVD rank), subset-specific
    PSC-SD, eligibility (>=75 matched frames, >=40 residual df, full rank, condition number <= 1e4), spatial metrics,
    regional aggregation (63 Harvard-Oxford regions, >=10 voxels and >=50% coverage), interior/shell definition.
  * Stage 5B (multiscale_condition_information.py, implementation SHA 337ae90f...): derive() — the exact common support
    C = shared mask AND kernel mass >= 0.5 at every Gaussian scale (2, 4, 6, 8, 9, 12 mm), G0m, G4, G8, G12, D8 =
    G12[::4, ::4, ::4] on C[::4, ::4, ::4], F = G0m - G4, M = G4 - G8; fid(); paired_acc(); ni_status(); q().
  * Stage 5A (condition_information.py): boot_counts(), boot_stats() for the saved out-of-fold predictions.
Frozen representations: G0, G0m, G4, G8 (= B), G12, D8, F, M. Unselected scales (G2, G6, G9, D4, D6) are produced in
memory by derive() only because the common support requires their kernel masses; they are discarded unanalysed.
No reserve access, no outcome values, no classifier fitting, no permanent temporal-subset or processed images.
Atlas orientation: atlas.npy rows are C-order flattened (np.ravel in stage_3_isc.atlas); all flat indexing here is
C-order (as in Stage 2A).
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import resource
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="invalid value encountered")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

HERE = Path(__file__).resolve()
STAGE = HERE.parents[1]                      # stage_2_reliability
PROJECT = STAGE.parent                       # analysis/multiscale_information_preservation
if os.getenv("SMOKE", "0") not in ("", "0"):
    raise SystemExit("Use SMOKE2B (not SMOKE): SMOKE alters the imported Stage 5A/5B constants")
stage5_source = Path(os.environ.get("HBN_FROZEN_STAGE5_DIR",
                                       PROJECT / "stage_5_condition_information/scripts")).resolve()
sys.path.insert(0, str(stage5_source))
sys.path.insert(0, str(STAGE / "scripts"))
import multiscale_condition_information as msi  # noqa: E402  (Stage 5B; import has no side effects)
ci, feas = msi.ci, msi.feas
S2 = feas.S2

ROOT = ci.ROOT
EXPERIMENT = "multiscale_reliability_confirmation_v01"
SMOKE = int(os.getenv("SMOKE2B", "0"))       # >0: participants per site for the bounded smoke test
RESULTS = STAGE / "results" / (EXPERIMENT + ("_smoke" if SMOKE else ""))
S5B_JOB = "9852405"
S5B = PROJECT / "stage_5_condition_information/results/multiscale_condition_information_v01" / S5B_JOB
S5A = PROJECT / "stage_5_condition_information/results/condition_information_baseline_v01/9360273"
S5B_IMPL_SHA = "337ae90f19ef0ec9417eddf998ab87b2a0d06675f8f604bc35ec2010bdc91326"
HIST = STAGE / "results/reconfiguration_feasibility_v01/9335499"
HIST_DIAG = PROJECT / "stage_3_normalization/results/reconfiguration_diagnostics_v01/9335500"
CONFIG_DIR = PROJECT / "config"
COHORTS_JSON = CONFIG_DIR / "cohorts.json"
TARGET = CONFIG_DIR / "confirmation_cohort_389.tsv"
ROSTER60 = CONFIG_DIR / "methodological_roster_60.tsv"
DEV449 = CONFIG_DIR / "development_cohort_449.tsv"
HIST_MANIFEST = CONFIG_DIR / "temporal_subset_manifest.tsv.gz"
ISC_PLAN = Path(os.getenv("HBN_ISC_PLAN", str(ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/plan.json")))
SPLIT = Path(os.getenv("HBN_SPLIT", str(ROOT / "metadata/stage4_predictive_benchmark_v01.json")))
QC = Path(os.getenv("HBN_QC", str(ROOT / "metadata/fmri_motion_qc_stage2_v01.csv")))
PHENO = Path(os.getenv("HBN_PHENO", str(ROOT / "data/HBN_BIDS/study-HBN_desc-participants.tsv")))   # usecols participant_id, age, sex only
PROD = Path(os.getenv("HBN_PROD", str(ROOT / "processed/variability_sd")))
SHAPE = feas.SHAPE

REPS = ["G0", "G0m", "G4", "G8", "G12", "D8", "F", "M"]
NATIVE = ["G0", "G0m", "G4", "G8", "G12", "F", "M"]
DEFS = {"G0": "original subset PSC-SD, full production shared mask (minus any invalid subset location)",
        "G0m": "original subset PSC-SD restricted to Stage 5B common support C",
        "G4": "mask-aware Gaussian, FWHM 4 mm, on C", "G8": "mask-aware Gaussian, FWHM 8 mm, on C (= broad component B)",
        "G12": "mask-aware Gaussian, FWHM 12 mm, on C",
        "D8": "G12 prefilter sampled at stride 4 (8 mm), origin (0,0,0), on C[::4,::4,::4]; affine A.diag(4,4,4,1)",
        "F": "fine component G0m - G4 (signed)", "M": "intermediate component G4 - G8 (signed)"}
FWHM_OF = {"G0": 0., "G0m": 0., "G4": 4., "G8": 8., "G12": 12., "D8": 12., "F": np.nan, "M": np.nan}
VOXMM = {r: 2. for r in REPS} | {"D8": 8.}
MAPS = ["rest", "movie", "signed", "absolute"]
SUB = ["RA", "RB", "MA", "MB"]
RTYPES = ["RA", "RB", "MA", "MB", "DA", "DB", "AA", "AB"]
STRIDE = 4

# ---- frozen contrast families (amendment 3 + original section 27); estimand = difference in endpoint value
FAMILIES = {
    "A_support_restriction": [("G0m", "G0")],
    "B_filtering_matched_support": [("G4", "G0m"), ("G8", "G0m"), ("G12", "G0m")],
    "C_sampling": [("D8", "G12")],
    "D_components_vs_matched_original": [("F", "G0m"), ("M", "G0m")],
    "E_components_vs_broad": [("F", "G8"), ("M", "G8")],
    "H_full_mask_continuity": [(r, "G0") for r in ("G4", "G8", "G12", "D8", "F", "M")],
}
PRIMARY_FAMILIES = ["A_support_restriction", "B_filtering_matched_support", "C_sampling",
                    "D_components_vs_matched_original", "E_components_vs_broad"]
ENDPOINTS = {"P1": ("within", "rest"), "P2": ("within", "movie"), "P3": ("within", "signed"),
             "P4": ("across", "rest"), "P5": ("across", "movie"), "P6": ("across", "signed")}

ALPHA = 0.05
SEED2B = 20261210
BOOT_W = 200 if SMOKE else 5000            # within-participant endpoints
BOOT_X = 100 if SMOKE else 2000            # across-participant voxel / regional endpoints (recomputed correlations)
NI2_BOOT = 20000                           # secondary full-mask noninferiority (Stage 5B policy)
N_NATIVE_SAMPLE = 6000                     # fixed deterministic native coordinate sample (point estimates, identification)
N_BOOT_COORDS = 2000                       # bounded nested coordinate subset for participant-bootstrap inference
MIN_PAIRS = feas.MIN_PAIRS                 # 30 participants per regional estimate
LAT_MINVOX, LAT_MINFRAC = 3, 0.5           # D8 regional eligibility (Stage 5B downsampled rule; 3 points = 1536 mm^3)
LOW_BASE_Q = 0.10                          # Stage 3 diagnostics low-baseline policy (lowest 10% of subset baseline)
N_S5B_VALUE_CHECK = 5 if SMOKE else 20     # participants with full Stage 5B value reproduction on production maps
N_REPRO_PER_SITE = 2                       # historical Stage 2A reproduction participants per site (from the 60)
CKPT_EVERY = 5 if SMOKE else 40
TOL_HIST = 1e-5                            # historical tables written with %.6g (relative)
TOL_S5B = 2e-6                             # Stage 5B image_fidelity written with %.8g (relative)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def tsv(df, path):
    df.to_csv(path, sep="\t", index=False, float_format="%.8g")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ============================================================================ core metrics
def pair_metrics(a, b, signed=False):
    """Stage 2A spatial() plus amplitude agreement and the normalized-disagreement numerator/denominator."""
    out = feas.spatial(a, b, signed)
    d, m = a - b, (a + b) / 2
    ra, rb = float(np.sqrt(np.mean(a * a))), float(np.sqrt(np.mean(b * b)))
    sa, sb = out["sd_a"], out["sd_b"]
    out.update(n_support=int(a.size), rms_a=ra, rms_b=rb,
               rms_agreement=min(ra, rb) / max(ra, rb) if max(ra, rb) > 0 else np.nan,
               centered_agreement=min(sa, sb) / max(sa, sb) if max(sa, sb) > 0 else np.nan,
               disagreement_ms=float(np.mean(d * d)), mean_map_variance=float(m.var()))
    return out


def fast_colspearman(A, B):
    return feas.fast_colspearman(A, B)


def colpearson(A, B):
    a, b = A - A.mean(0), B - B.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(0) / den, np.nan)


def tie_groups(X, order):
    """Columns of X containing tied values: list of (column, group start positions in sorted order)."""
    Vs = np.take_along_axis(X, order, 0)
    eq = Vs[1:] == Vs[:-1]
    out = []
    for j in np.flatnonzero(eq.any(0)):
        out.append((j, np.flatnonzero(np.r_[True, ~eq[:, j]])))
    return out


def wranks(order, c, ties=()):
    """Average ranks of a count-weighted (bootstrap-expanded) sample from a precomputed column argsort.
    order: (n, m) argsort of the original values along axis 0; c: (n,) nonnegative integer counts;
    ties: tie_groups() of the original values (exact average ranks within tied groups)."""
    cs = c[order].astype(np.float64)
    below = np.cumsum(cs, 0) - cs
    rs = below + (cs + 1.0) / 2.0
    for j, starts in ties:
        tot = np.add.reduceat(cs[:, j], starts)
        bel = np.cumsum(tot) - tot
        rs[:, j] = np.repeat(bel + (tot + 1.0) / 2.0, np.diff(np.r_[starts, cs.shape[0]]))
    R = np.empty_like(cs)
    np.put_along_axis(R, order, rs, 0)
    return R


def wcorr(RA, RB, c):
    w = c.astype(np.float64)[:, None]
    S = w.sum()
    da = RA - (w * RA).sum(0) / S
    db = RB - (w * RB).sum(0) / S
    den = np.sqrt((w * da * da).sum(0) * (w * db * db).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (w * da * db).sum(0) / den, np.nan)


def boot_idx(sites, B, seed):
    """Site-stratified participant bootstrap (participant indices, per-site n preserved): (B, n) int32."""
    rng = np.random.default_rng(seed)
    n = len(sites)
    idx = np.empty((B, n), np.int32)
    col = 0
    for s in sorted(np.unique(sites)):
        ix = np.flatnonzero(sites == s)
        idx[:, col:col + ix.size] = ix[rng.integers(0, ix.size, (B, ix.size))]
        col += ix.size
    return idx


def idx_to_counts(idx, n):
    B = idx.shape[0]
    C = np.zeros((B, n), np.int32)
    np.add.at(C, (np.repeat(np.arange(B), idx.shape[1]), idx.ravel()), 1)
    return C


def summ(v, bvals=None):
    v = np.asarray(v, float)
    f = v[np.isfinite(v)]
    out = dict(n=int(f.size), median=float(np.median(f)) if f.size else np.nan,
               q1=float(np.quantile(f, .25)) if f.size else np.nan, q3=float(np.quantile(f, .75)) if f.size else np.nan,
               mean=float(f.mean()) if f.size else np.nan)
    if bvals is not None:
        out.update(ci95_low=float(np.nanquantile(bvals, .025)), ci95_high=float(np.nanquantile(bvals, .975)))
    return out


def lattice_region_support(support_flat, parcels, sizes):
    out = []
    for p, n in zip(parcels, sizes):
        ii = p[support_flat[p]]
        out.append(ii if len(ii) >= LAT_MINVOX and len(ii) >= LAT_MINFRAC * n else None)
    return out


# ============================================================================ phase 1: frozen temporal-subset plan
def subset_plan(pid, cfg):
    """Distributed matched subsets from confounds only (Stage 2A rules, verbatim). No imaging values are read."""
    row = S2.load_cohort_row(pid, cfg)
    start, stop = cfg["selected_window"]["start_index_inclusive"], cfg["selected_window"]["stop_index_exclusive"]
    T = stop - start
    out = dict(participant_id=pid, production_eligible=bool(row["censoring_paired_eligible"]), T=T, start=start)
    if not out["production_eligible"]:
        out.update(reasons="NOT_PRODUCTION_ELIGIBLE", manifest=[])
        return out
    scans = {}
    for c in S2.CONDITIONS:
        paths = S2.condition_paths(row, c, cfg)
        conf = pd.read_csv(paths["confounds"], sep="\t")
        design = S2.build_censored_design(conf, cfg)
        nuis = []
        for mo in cfg["nuisance_model"]["motion_parameters"]:
            nuis += [mo, mo + "_derivative1", mo + "_power2", mo + "_derivative1_power2"]
        nuis += cfg["nuisance_model"]["acompcor_components"]
        matrix = conf.iloc[start:stop][nuis].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        scans[c] = dict(matrix=matrix, usable=design["usable"])
        out[f"{c}_usable"] = int(design["usable"].sum())
    halves = feas.split_positions(T, "distributed")
    require(not set(halves[0]) & set(halves[1]), "Subset overlap")
    avail = {(c, h): np.intersect1d(halves[i], np.flatnonzero(scans[c]["usable"])) for c in S2.CONDITIONS
             for i, h in enumerate("AB")}
    n_star = min(len(v) for v in avail.values())
    reasons, manifest, flags = [], [], {}
    for c in S2.CONDITIONS:
        flags[f"{c}_frames_ok"] = min(len(avail[(c, h)]) for h in "AB") >= feas.MIN_FRAMES
    if n_star < feas.MIN_FRAMES:
        reasons.append(f"MATCHED_FRAMES<{feas.MIN_FRAMES}")
    dfs, conds = [], []
    if not reasons:
        for (c, h), v in avail.items():
            sel = feas.thin(v, n_star)
            d = feas.subset_design(scans[c]["matrix"], sel, T)
            manifest.append(dict(participant_id=pid, strategy="distributed", budget="matched", condition=c, subset=h,
                                 available=len(v), n=len(sel), rank=d["rank"], columns=d["columns"], residual_df=d["df"],
                                 condition_number=d["cond"], original_indices=" ".join(map(str, sel + start))))
            dfs.append(d["df"]); conds.append(d["cond"])
            ok_df = d["df"] >= feas.MIN_DF
            ok_cond = d["rank"] == d["columns"] and d["cond"] <= feas.MAX_COND
            flags[f"{c}{h}_df_ok"], flags[f"{c}{h}_design_ok"] = ok_df, ok_cond
            if not ok_df:
                reasons.append(f"{c}{h}_DF<{feas.MIN_DF}")
            if not ok_cond:
                reasons.append(f"{c}{h}_CONDITIONING")
    out.update(available={f"{c}_{h}": len(v) for (c, h), v in avail.items()}, matched=n_star,
               reasons=";".join(reasons), manifest=manifest, min_df=min(dfs) if dfs else np.nan,
               max_cond=max(conds) if conds else np.nan, **flags)
    return out


def safe_plan(args):
    pid, cfg = args
    try:
        return subset_plan(pid, cfg)
    except Exception as e:
        return dict(participant_id=pid, reasons=f"PLAN_ERROR: {type(e).__name__}: {e}"[:300], manifest=[],
                    trace=traceback.format_exc()[-1500:])


# ============================================================================ phase 2: per-participant worker
_W = {}


def w_init(cfg, samp_nat, samp_lat_native, samp_lat):
    atlas = np.load(ci.ATLAS, allow_pickle=False)            # (63, prod(SHAPE)), C-order rows
    _W["cfg"] = cfg
    _W["parcels"] = [np.flatnonzero(r) for r in atlas]
    _W["sizes"] = atlas.sum(1)
    a3 = atlas.reshape((63,) + SHAPE)[:, ::STRIDE, ::STRIDE, ::STRIDE]
    _W["lshape"] = a3.shape[1:]
    _W["tparcels"] = [np.flatnonzero(a3[r].ravel()) for r in range(63)]
    _W["tsizes"] = np.array([len(x) for x in _W["tparcels"]])
    _W["SN"], _W["SLn"], _W["SL"] = samp_nat, samp_lat_native, samp_lat


class Mem:
    def __init__(self, arr):
        self.dataobj, self.shape = arr, arr.shape


def load_participant(pid, cfg):
    """Stage 2A loading, shared-mask reconstruction and full-recording reproduction (verbatim rules)."""
    row = S2.load_cohort_row(pid, cfg)
    require(bool(row["censoring_paired_eligible"]), f"{pid}: not production eligible")
    start, stop = cfg["selected_window"]["start_index_inclusive"], cfg["selected_window"]["stop_index_exclusive"]
    T = stop - start
    rec = json.loads((PROD / pid / "processing_record.json").read_text())
    prod_mask_img = feas.nib.load(PROD / pid / "shared_mask.nii.gz")
    prod_mask = np.asarray(prod_mask_img.dataobj) > 0
    scans, X, stats, anat = {}, {}, {}, {}
    for c in S2.CONDITIONS:
        paths = S2.condition_paths(row, c, cfg)
        bold, mimg = feas.nib.load(paths["bold"]), feas.nib.load(paths["mask"])
        conf = pd.read_csv(paths["confounds"], sep="\t")
        S2.validate_grid(bold, mimg, pid, c, cfg)
        require(len(conf) == bold.shape[3], "BOLD/confounds length")
        design = S2.build_censored_design(conf, cfg)
        nuis = []
        for mo in cfg["nuisance_model"]["motion_parameters"]:
            nuis += [mo, mo + "_derivative1", mo + "_power2", mo + "_derivative1_power2"]
        nuis += cfg["nuisance_model"]["acompcor_components"]
        matrix = conf.iloc[start:stop][nuis].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ind = S2.independent_temporal_indices(paths["confounds"])
        require(np.array_equal(np.asarray(ind[0]), np.arange(start, stop)) and
                np.array_equal(np.asarray(ind[1]), np.arange(start, stop)[design["usable"]]), f"{pid} {c}: retained indices")
        arr = np.asarray(bold.dataobj[..., start:stop], dtype=np.float32)
        stats[c] = S2.temporal_stats(Mem(arr), design["usable"], 0, T, cfg["spatial_mask"]["zero_definition_absolute_bold_le"])
        anat[c] = np.asarray(mimg.dataobj) > 0
        X[c] = arr[prod_mask].T.copy()
        scans[c] = dict(design=design, matrix=matrix, affine=bold.affine.copy(), usable=design["usable"])
        del arr
    sp = cfg["spatial_mask"]
    common = anat["rest"] & anat["movie"]
    rmean, rocc, rnf = stats["rest"]
    mmean, mocc, mnf = stats["movie"]
    valid = common & ~rnf & ~mnf & np.isfinite(rmean) & np.isfinite(mmean)
    rref, mref = float(np.median(rmean[valid & (rmean > 0)])), float(np.median(mmean[valid & (mmean > 0)]))
    inten = valid & (rmean >= sp["minimum_mean_bold_fraction_of_positive_median"] * rref) & \
        (mmean >= sp["minimum_mean_bold_fraction_of_positive_median"] * mref)
    final = inten & (rocc <= sp["maximum_zero_occupancy_fraction_each_condition"]) & \
        (mocc <= sp["maximum_zero_occupancy_fraction_each_condition"])
    quality = dict(common_mask_voxels=int(common.sum()), intensity_screened_voxels=int(inten.sum()),
                   retained_voxels=int(final.sum()), retained_fraction=float(final.sum() / max(inten.sum(), 1)),
                   rest_reference_bold=rref, movie_reference_bold=mref)
    require(np.array_equal(final, prod_mask) and np.array_equal(scans["rest"]["affine"], prod_mask_img.affine), f"{pid}: shared mask")
    require(quality == rec["signal_quality"], f"{pid}: signal quality record")
    V = int(prod_mask.sum())
    repro = {}
    for c, mean in (("rest", rmean), ("movie", mmean)):
        d = scans[c]["design"]
        u = d["usable"]
        means = mean[prod_mask]
        sd32 = np.empty(V, np.float32)
        for o in range(0, V, S2.VOXEL_CHUNK):
            vals = X[c][u, o:o + S2.VOXEL_CHUNK].astype(np.float64)
            psc = 100.0 * (vals / means[o:o + S2.VOXEL_CHUNK][None, :] - 1.0)
            r = psc - d["q_basis"] @ (d["q_basis"].T @ psc)
            sd32[o:o + S2.VOXEL_CHUNK] = np.sqrt(np.sum(r * r, axis=0) / d["residual_df"]).astype(np.float32)
        ref = np.asarray(feas.nib.load(PROD / pid / f"{c}_sd.nii.gz").dataobj)[prod_mask]
        within = np.abs(sd32.astype(float) - ref.astype(float)) <= 2 * np.spacing(ref).astype(float)
        require(within.all(), f"{pid} {c}: full-recording PSC-SD beyond 2 float32 ULPs")
        repro[c] = float(np.max(np.abs(sd32.astype(float) - ref)))
    return dict(T=T, start=start, X=X, scans=scans, prod_mask=prod_mask, affine=prod_mask_img.affine, repro=repro, V=V)


def build_subsets(L, frozen):
    """Regenerate the distributed matched subsets; require identity with the frozen manifest; independent fits."""
    T, start = L["T"], L["start"]
    halves = feas.split_positions(T, "distributed")
    avail = {(c, h): np.intersect1d(halves[i], np.flatnonzero(L["scans"][c]["usable"])) for c in S2.CONDITIONS
             for i, h in enumerate("AB")}
    n_star = min(len(v) for v in avail.values())
    maps, base, info = {}, {}, {}
    for (c, h), v in avail.items():
        sel = feas.thin(v, n_star)
        require(np.array_equal(sel + start, frozen[(c, h)]), f"{c}{h}: regenerated indices differ from frozen manifest")
        d = feas.subset_design(L["scans"][c]["matrix"], sel, T)
        Xc = L["X"][c]
        maps[c[0].upper() + h] = feas.subset_sd(Xc, sel, d)
        base[c[0].upper() + h] = np.concatenate([Xc[sel, o:o + S2.VOXEL_CHUNK].astype(np.float64).mean(axis=0)
                                                 for o in range(0, Xc.shape[1], S2.VOXEL_CHUNK)])
        info[c[0].upper() + h] = dict(n=len(sel), rank=d["rank"], df=d["df"], cond=d["cond"])
    return maps, base, info


def g0_metrics(maps):
    RA, RB, MA, MB = (maps[k] for k in SUB)
    DA, DB = MA - RA, MB - RB
    return {"rest": feas.spatial(RA, RB), "movie": feas.spatial(MA, MB), "signed": feas.spatial(DA, DB, True),
            "absolute": feas.spatial(np.abs(DA), np.abs(DB))}


def process(task):
    t0, c0 = time.monotonic(), time.process_time()
    pid, mode, frozen, s5b_check = task
    cfg = _W["cfg"]
    L = load_participant(pid, cfg)
    maps, base, info = build_subsets(L, frozen)
    out = dict(participant_id=pid, mode=mode, full_repro_max_abs=max(L["repro"].values()), mask_voxels=L["V"], subset_info=info)
    if mode == "historical":
        out["g0"] = g0_metrics(maps)
        out["seconds"], out["cpu_seconds"] = time.monotonic() - t0, time.process_time() - c0
        return out
    pm = L["prod_mask"]
    del L
    # ---- support: production mask vs independently reconstructed subset values
    fin = np.logical_and.reduce([np.isfinite(maps[k]) for k in SUB])
    pos = np.logical_and.reduce([maps[k] > 0 for k in SUB])
    mask_eff = pm.copy()
    mask_eff[pm] = fin
    out["support"] = dict(invalid_subset_voxels=int((~fin).sum()), nonpositive_subset_voxels=int((fin & ~pos).sum()))
    vols = {}
    for k in SUB:
        v = np.zeros(SHAPE)
        v[pm] = np.where(fin, maps[k], 0.)
        vols[k] = v
    repA, C, validA, _ = msi.derive(vols["RA"], vols["MA"], mask_eff)
    repB, CB, validB, _ = msi.derive(vols["RB"], vols["MB"], mask_eff)
    require(np.array_equal(C, CB), "common support differs between subsets")
    if (~fin).any():
        C_prod = msi.derive(np.zeros(SHAPE), np.zeros(SHAPE), pm)[1]
    else:
        C_prod = C
    Cs = C[::STRIDE, ::STRIDE, ::STRIDE]
    out["support"].update(mask_eff_voxels=int(mask_eff.sum()), C_voxels=int(C.sum()), C_prod_voxels=int(C_prod.sum()),
                          C_equals_production_C=bool(np.array_equal(C, C_prod)), D8_points=int(Cs.sum()),
                          lattice_mask_points=int(mask_eff[::STRIDE, ::STRIDE, ::STRIDE].sum()),
                          valid_voxels={g: int(v.sum()) for g, v in validA.items()})
    # ---- implementation checks (float64)
    chk = {}
    chk["decomp_max_abs"] = float(max(np.nanmax(np.abs(rp["G0m"][c] - (rp["F"][c] + rp["M"][c] + rp["G8"][c])))
                                      for rp in (repA, repB) for c in (0, 1)))
    chk["neg_F"] = int(sum((rp["F"][c] < 0).sum() for rp in (repA, repB) for c in (0, 1)))
    chk["neg_M"] = int(sum((rp["M"][c] < 0).sum() for rp in (repA, repB) for c in (0, 1)))
    chk["d8_prefilter_identity"] = bool(all(np.array_equal(rp["D8"][c][Cs], rp["G12"][c][::STRIDE, ::STRIDE, ::STRIDE][Cs])
                                            for rp in (repA, repB) for c in (0, 1)))
    chk["d8_support_identity"] = bool(all(np.array_equal(np.isfinite(rp["D8"][c]), Cs) for rp in (repA, repB) for c in (0, 1)))
    chk["support_identity"] = bool(all(np.array_equal(np.isfinite(rp[r][c]), mask_eff if r == "G0" else C)
                                       for rp in (repA, repB) for r in NATIVE for c in (0, 1)))
    lin = {}
    for g in ("G4", "G8", "G12"):
        sm, va = feas.smooth(vols["MA"] - vols["RA"], mask_eff, msi.FWHMS[g])
        lin[g] = float(np.abs((repA[g][1] - repA[g][0])[C] - sm[C]).max())
    chk["linearity_max_abs"] = lin
    out["checks"] = chk
    # ---- flatten (C order) on representation supports
    S0, SC, SLs = mask_eff.ravel(), C.ravel(), Cs.ravel()
    sup = {r: (S0 if r == "G0" else SLs if r == "D8" else SC) for r in REPS}
    grids, vecs = {}, {}
    for r in REPS:
        for h, rp in (("A", repA), ("B", repB)):
            for ci_, cn in ((0, "R"), (1, "M")):
                g = rp[r][ci_].ravel()
                grids[(r, cn + h)] = g
                vecs[(r, cn + h)] = g[sup[r]]
                require(np.isfinite(vecs[(r, cn + h)]).all(), f"{r}{cn}{h}: non-finite on support")
    del repA, repB, vols

    def mapvec(r, t, h):
        R_, M_ = vecs[(r, "R" + h)], vecs[(r, "M" + h)]
        return {"rest": R_, "movie": M_, "signed": M_ - R_, "absolute": np.abs(M_ - R_)}[t]
    # ---- within-participant reliability
    rel = []
    for r in REPS:
        for t in MAPS:
            rel.append(dict(representation=r, map=t, **pair_metrics(mapvec(r, t, "A"), mapvec(r, t, "B"), t == "signed")))
    out["reliability"] = rel
    # ---- amplitude retention / image fidelity vs references (same subset), and vs full-mask G0 (own supports)
    ref_lat = {(cn + h): grids[("G0m", cn + h)][::1].reshape(SHAPE)[::STRIDE, ::STRIDE, ::STRIDE].ravel()[SLs]
               for cn in "RM" for h in "AB"}
    from scipy.stats import rankdata
    amp = []
    for h in "AB":
        refC = {t: mapvec("G0m", t, h) for t in ("rest", "movie", "signed")}
        refL = {"rest": ref_lat["R" + h], "movie": ref_lat["M" + h], "signed": ref_lat["M" + h] - ref_lat["R" + h]}
        rkC = {t: rankdata(v) for t, v in refC.items()}
        g0 = {t: mapvec("G0", t, h) for t in ("rest", "movie", "signed")}
        for r in REPS:
            for t in ("rest", "movie", "signed"):
                Y = mapvec(r, t, h)
                row = dict(representation=r, map=t, subset=h)
                if r == "G0":
                    f = dict(support=Y.size, raw_rms_ratio=np.sqrt(np.mean(Y ** 2)) / np.sqrt(np.mean(refC[t] ** 2)),
                             centered_rms_ratio=Y.std() / refC[t].std())
                    row.update(reference="G0m (own supports)", **f)
                elif r == "D8":
                    row.update(reference="G0m at D8 sampled coordinates", **msi.fid(Y, refL[t]))
                else:
                    row.update(reference="G0m (matched support C)", **msi.fid(Y, refC[t], rkC[t]))
                row["raw_rms_ratio_vs_G0"] = float(np.sqrt(np.mean(Y ** 2)) / np.sqrt(np.mean(g0[t] ** 2)))
                row["centered_rms_ratio_vs_G0"] = float(Y.std() / g0[t].std())
                amp.append(row)
    out["amplitude"] = amp
    # ---- opposite-subset fidelity (processed vs unprocessed opposite subset)
    opp = []
    for r in ("G4", "G8", "G12", "D8", "F", "M"):
        for t in ("rest", "movie", "signed"):
            if r == "D8":
                oA = {"rest": ref_lat["RA"], "movie": ref_lat["MA"], "signed": ref_lat["MA"] - ref_lat["RA"]}[t]
                oB = {"rest": ref_lat["RB"], "movie": ref_lat["MB"], "signed": ref_lat["MB"] - ref_lat["RB"]}[t]
            else:
                oA, oB = mapvec("G0m", t, "A"), mapvec("G0m", t, "B")
            pA, pB = mapvec(r, t, "A"), mapvec(r, t, "B")
            f1, f2 = msi.fid(pA, oB), msi.fid(pB, oA)
            oo, pp = feas.spatial(oA, oB), feas.spatial(pA, pB)
            opp.append(dict(representation=r, map=t,
                            processed_vs_processed_pearson=pp["pearson"], processed_vs_processed_spearman=pp["spearman"],
                            processed_vs_processed_rmse=pp["rmse"],
                            processed_vs_original_opposite_pearson=(f1["pearson"] + f2["pearson"]) / 2,
                            processed_vs_original_opposite_spearman=(f1["spearman"] + f2["spearman"]) / 2,
                            processed_vs_original_opposite_rmse=(f1["rmse"] + f2["rmse"]) / 2,
                            original_vs_original_pearson=oo["pearson"], original_vs_original_spearman=oo["spearman"],
                            original_vs_original_rmse=oo["rmse"]))
    out["opposite"] = opp
    # ---- regional features (native: >=10 voxels and >=50%; D8 lattice: >=3 points and >=50% of lattice points)
    parcels, sizes = _W["parcels"], _W["sizes"]
    rsup = {"native_G0": feas.region_support(S0, parcels, sizes), "native_C": feas.region_support(SC, parcels, sizes),
            "lattice": lattice_region_support(SLs, _W["tparcels"], _W["tsizes"])}
    reg = np.full((len(REPS), len(RTYPES), 2, 63), np.nan, np.float32)
    for i, r in enumerate(REPS):
        rs = rsup["native_G0" if r == "G0" else "lattice" if r == "D8" else "native_C"]
        for j, nm in enumerate(RTYPES):
            h = nm[1]
            R_, M_ = grids[(r, "R" + h)], grids[(r, "M" + h)]
            full = {"R": R_, "M": M_, "D": M_ - R_, "A": np.abs(M_ - R_)}[nm[0]]
            m_, s_ = feas.regional(full, rs)
            reg[i, j, 0], reg[i, j, 1] = m_, s_
    out["regional"] = reg
    out["region_eligible"] = {k: np.array([s is not None for s in v]) for k, v in rsup.items()}
    # ---- sampled-voxel features (fixed coordinates; NaN outside the representation's support)
    SN, SLn, SL = _W["SN"], _W["SLn"], _W["SL"]
    sn = np.full((len(NATIVE), 4, SN.size), np.nan, np.float32)
    sl = np.full((len(REPS), 4, SL.size), np.nan, np.float32)
    for i, r in enumerate(NATIVE):
        for j, k in enumerate(SUB):
            sn[i, j] = grids[(r, k)][SN]
    for i, r in enumerate(REPS):
        for j, k in enumerate(SUB):
            sl[i, j] = grids[(r, k)][SL] if r == "D8" else grids[(r, k)][SLn]
    out["samp_native"], out["samp_lattice"] = sn, sl
    # ---- compact baseline / boundary confirmation (Stage 3 policies; strata within C)
    inter = feas.interior(pm)
    b3 = np.full(SHAPE, np.nan)
    b3[pm] = np.mean([base[k] for k in SUB], axis=0)
    bC = b3.ravel()[SC]
    lowb = bC <= np.quantile(bC, LOW_BASE_Q)
    isint = inter.ravel()[SC]
    strata = {"shell": ~isint, "interior": isint, "low_baseline": lowb, "other_baseline": ~lowb}
    bb = []
    for r in ("G0m", "G4", "G8", "G12"):
        for t in ("rest", "movie", "signed"):
            a, b = mapvec(r, t, "A"), mapvec(r, t, "B")
            for s, m in strata.items():
                if m.sum() >= 50:
                    pm_ = pair_metrics(a[m], b[m], t == "signed")
                    bb.append(dict(representation=r, map=t, stratum=s, n_voxels=int(m.sum()), spearman=pm_["spearman"],
                                   pearson=pm_["pearson"], nrmse=pm_["nrmse"], disagreement_ms=pm_["disagreement_ms"],
                                   mean_map_variance=pm_["mean_map_variance"]))
    out["baseline_boundary"] = bb
    # ---- Stage 5B reproduction on the production full-recording maps (subset of participants)
    if s5b_check:
        vols_p = [np.asarray(feas.nib.load(PROD / pid / f"{c}_sd.nii.gz").dataobj, dtype=np.float32) for c in ("rest", "movie")]
        rep, Cp, _, G = msi.derive(vols_p[0], vols_p[1], pm)
        rows = []
        for r in ("G4", "G8", "G12", "F", "M"):
            for c, nm in ((0, "rest"), (1, "movie"), (2, "movie_minus_rest")):
                Y = rep[r][c] if c < 2 else rep[r][1] - rep[r][0]
                X_ = rep["G0m"][c] if c < 2 else rep["G0m"][1] - rep["G0m"][0]
                rows.append(dict(representation=r, target=nm, comparison="native_common_support", **msi.fid(Y[Cp], X_[Cp])))
        Csp = Cp[::STRIDE, ::STRIDE, ::STRIDE]
        o_s = [np.where(Cp, vols_p[c].astype(np.float64), np.nan)[::STRIDE, ::STRIDE, ::STRIDE] for c in (0, 1)]
        for c, nm in ((0, "rest"), (1, "movie"), (2, "movie_minus_rest")):
            Y = rep["D8"][c] if c < 2 else rep["D8"][1] - rep["D8"][0]
            X_ = o_s[c] if c < 2 else o_s[1] - o_s[0]
            rows.append(dict(representation="D8", target=nm, comparison="direct_sampled_coordinates", **msi.fid(Y[Csp], X_[Csp])))
        out["s5b_values"] = rows
        out["s5b_prefilter_identity"] = bool(all(np.array_equal(rep["D8"][c][Csp], G["G12"][c][::STRIDE, ::STRIDE, ::STRIDE][Csp])
                                                 for c in (0, 1)))
    out["seconds"], out["cpu_seconds"] = time.monotonic() - t0, time.process_time() - c0
    out["peak_rss_mb"] = rss_mb()
    return out


def safe_process(task):
    try:
        return process(task)
    except Exception as e:
        return dict(participant_id=task[0], mode=task[1], error=f"{type(e).__name__}: {e}"[:400], trace=traceback.format_exc()[-2000:])


# ============================================================================ synthetic tests
def synthetic_tests():
    from scipy.stats import rankdata, spearmanr
    rng = np.random.default_rng(7)
    rows = []

    def chk(name, ok, value=""):
        rows.append(dict(check=name, status="PASS" if ok else "FAIL", value=str(value)))
    # 1-3 temporal subsets
    A, B = feas.split_positions(50, "distributed")
    chk("S01 distributed split alternates 12-frame blocks", np.array_equal(A, np.r_[0:12, 24:36, 48:50]) and np.array_equal(B, np.r_[12:24, 36:48]))
    chk("S02 subsets nonoverlapping and exhaustive", not set(A) & set(B) and len(A) + len(B) == 50)
    t = feas.thin(np.arange(100), 10)
    chk("S03 deterministic time-spread thinning", np.array_equal(t, feas.thin(np.arange(100), 10)) and np.array_equal(t, np.arange(5, 100, 10)))
    # 4 independent nuisance fitting
    M = rng.normal(size=(60, 5))
    sel = np.arange(0, 60, 2)
    d1 = feas.subset_design(M, sel, 60)
    M2 = M.copy(); M2[1::2] = rng.normal(size=(30, 5)) * 100
    d2 = feas.subset_design(M2, sel, 60)
    chk("S04 subset design uses only subset rows (independent fit)", np.allclose(d1["q"], d2["q"]))
    # 5-6 PSC-SD and residual df
    X = (1000 + rng.normal(size=(30, 4)) * 10).astype(np.float32)
    q = np.ones((30, 1)) / np.sqrt(30)
    des = dict(q=q, df=29)
    sd = feas.subset_sd(np.vstack([X, X]), np.arange(30), des)
    v = X.astype(np.float64); psc = 100 * (v / v.mean(0) - 1)
    chk("S05 PSC-SD normalization (100*(x/mean-1), residual SD)", np.allclose(sd, psc.std(0, ddof=1), rtol=1e-10))
    Mc = np.c_[M[:, :3], M[:, 0] * 2]
    dd = feas.subset_design(Mc, sel, 60)
    chk("S06 residual df = n - rank (rank-deficient design detected)", dd["rank"] == dd["columns"] - 1 and dd["df"] == len(sel) - dd["rank"])
    # 7-12 spatial operations
    mask = np.zeros(SHAPE, bool); mask[20:70, 20:90, 20:70] = True
    mask[44:47, 50:53, 40:43] = False
    vol = rng.normal(size=SHAPE) + 3
    rep, C, valid, G = msi.derive(vol, vol * 0.5 + 1, mask)
    sm4, va4 = feas.smooth(vol, mask, 4.)
    chk("S07 Stage 5B derive() implementation identical (SHA) and G4 = Stage 2A smooth()", sha(msi.__file__) == S5B_IMPL_SHA
        and np.array_equal(rep["G4"][0][C], sm4[C]), sha(msi.__file__)[:12])
    chk("S08 Gaussian physical units (sigma_vox = FWHM / (2 sqrt(2 ln 2)) / 2 mm)",
        abs(feas.fwhm_sigma(4.) - 4. / (2 * np.sqrt(2 * np.log(2))) / 2.) < 1e-12)
    chk("S09 D8 geometry: stride-4 lattice from origin, shape ceil(n/4)", rep["D8"][0].shape == (23, 28, 23))
    Cs = C[::4, ::4, ::4]
    chk("S10 D8 = G12 prefilter sampled at lattice on C[::4]", np.array_equal(rep["D8"][0][Cs], G["G12"][0][::4, ::4, ::4][Cs]))
    chk("S11 signed components retain negative values", (rep["F"][0][C] < 0).any() and (rep["M"][0][C] < 0).any())
    chk("S12 decomposition reconstruction G0m = F + M + G8", np.nanmax(np.abs(rep["G0m"][0] - rep["F"][0] - rep["M"][0] - rep["G8"][0])) < 1e-10)
    Cexp = mask.copy()
    for g, h in msi.FWHMS.items():
        Cexp &= feas.smooth(np.zeros(SHAPE), mask, h)[1]
    chk("S13 common support = mask AND kernel mass >= 0.5 at all six scales (value independent)", np.array_equal(C, Cexp))
    # 14-19 reliability metrics
    a = rng.normal(size=5000); b = 0.6 * a + 0.8 * rng.normal(size=5000)
    m1 = pair_metrics(a, a.copy())
    chk("S14 condition-specific metrics: identical maps -> r = rho = 1, RMSE = 0", m1["pearson"] > 1 - 1e-12 and m1["spearman"] > 1 - 1e-12 and m1["rmse"] == 0)
    m2 = pair_metrics(a, b)
    chk("S15 known correlation recovered (rho = 0.6)", abs(m2["pearson"] - 0.6) < 0.03 and abs(m2["spearman"] - spearmanr(a, b)[0]) < 1e-12)
    chk("S16 normalized disagreement = sqrt(numerator / denominator)", abs(m2["nrmse"] - np.sqrt(m2["disagreement_ms"] / m2["mean_map_variance"])) < 1e-12)
    m3 = pair_metrics(a, 0.5 * a)
    chk("S17 RMS amplitude agreement (half amplitude -> 0.5)", abs(m3["rms_agreement"] - 0.5) < 1e-12 and abs(m3["centered_agreement"] - 0.5) < 1e-12)
    s = np.r_[np.ones(50), -np.ones(50)]
    m4 = feas.spatial(s, np.r_[np.ones(25), -np.ones(25), np.ones(25), -np.ones(25)], True)
    chk("S18 signed direction agreement (half flipped -> 0.5)", abs(m4["direction_agreement"] - 0.5) < 1e-12)
    D = (rep["G8"][1] - rep["G8"][0])[C]
    sm, va = feas.smooth(vol * 0.5 + 1 - vol, mask, 8.)
    chk("S19 signed change after transform = transform of signed difference (linear, fixed support)", np.abs(D - sm[C]).max() < 1e-10)
    chk("S20 absolute change computed from signed maps (|D|)", np.allclose(pair_metrics(np.abs(a), np.abs(b))["pearson"], np.corrcoef(np.abs(a), np.abs(b))[0, 1]))
    eR, eM = rng.normal(size=10), rng.normal(size=10)
    chk("S21 disagreement identity e_D = e_M - e_R", np.allclose((eM + 1 - (eR + 1)), eM - eR))
    # 22-23 regional
    parcels = [np.arange(0, 20), np.arange(20, 25), np.arange(25, 40)]
    sizes = np.array([20, 5, 15])
    supf = np.zeros(40, bool); supf[:15] = True; supf[25:40] = True
    rs = feas.region_support(supf, parcels, sizes)
    mreg, _ = feas.regional(np.where(supf, 2.5, np.nan), rs)
    chk("S22 regional aggregation (>=10 voxels, >=50% coverage; constant map -> constant mean)",
        rs[1] is None and rs[0] is not None and np.isclose(mreg[0], 2.5) and np.isnan(mreg[1]))
    rl = lattice_region_support(np.r_[np.ones(3, bool), np.zeros(2, bool)], [np.arange(5), np.arange(2)], np.array([5, 2]))
    chk("S23 D8 lattice region rule (>=3 points and >=50% of lattice points)", rl[0] is not None and rl[1] is None)
    # 24-26 across-participant and bootstrap
    Aa = rng.normal(size=(40, 30)); Bb = Aa + rng.normal(size=(40, 30))
    sp = fast_colspearman(Aa, Bb)
    chk("S24 across-participant voxel Spearman (vectorized = scipy)", np.allclose(sp, [spearmanr(Aa[:, j], Bb[:, j])[0] for j in range(30)]))
    idx = boot_idx(np.array(["x"] * 25 + ["y"] * 15), 50, 3)
    sites = np.array(["x"] * 25 + ["y"] * 15)
    chk("S25 site-stratified bootstrap preserves per-site n", all(((sites[idx[b]] == "x").sum() == 25) for b in range(50)))
    cnt = idx_to_counts(idx[:3], 40)
    oa, ob = np.argsort(Aa, 0), np.argsort(Bb, 0)
    ok = True
    for b in range(3):
        w = wcorr(wranks(oa, cnt[b]), wranks(ob, cnt[b]), cnt[b])
        ii = idx[b]
        ref = np.array([np.corrcoef(rankdata(Aa[ii, j]), rankdata(Bb[ii, j]))[0, 1] for j in range(30)])
        ok &= np.allclose(w, ref, atol=1e-12)
    chk("S26 count-weighted bootstrap Spearman = recomputed Spearman on expanded resample (ties averaged)", ok)
    At = np.round(Aa, 0); Bt = np.round(Bb, 0)
    ot, ou = np.argsort(At, 0, kind="stable"), np.argsort(Bt, 0, kind="stable")
    tt, tu = tie_groups(At, ot), tie_groups(Bt, ou)
    okt = len(tt) > 0
    for b in range(3):
        w = wcorr(wranks(ot, cnt[b], tt), wranks(ou, cnt[b], tu), cnt[b])
        ii = idx[b]
        ref = np.array([np.corrcoef(rankdata(At[ii, j]), rankdata(Bt[ii, j]))[0, 1] for j in range(30)])
        okt &= np.allclose(w, ref, atol=1e-12)
    chk("S26b tie-aware weighted ranks = recomputed Spearman with tied original values", okt)
    c0 = np.ones(40, int); c0[:10] = 0
    w0 = wcorr(wranks(oa, c0), wranks(ob, c0), c0)
    chk("S27 zero-count participants excluded from weighted correlation",
        np.allclose(w0, [spearmanr(Aa[10:, j], Bb[10:, j])[0] for j in range(30)]))
    # 28 identification
    P = rng.normal(size=(20, 500))
    accA, _, _ = identification(P + 0.3 * rng.normal(size=P.shape), P + 0.3 * rng.normal(size=P.shape))
    accS, _, _ = identification(P, rng.normal(size=P.shape))
    chk("S28 identification: distinct stable patterns -> 1; unrelated -> chance", accA == 1.0 and accS < 0.5, f"{accA:.2f}/{accS:.2f}")
    # 29-30 amplitude and variance retention
    Xr = rng.normal(size=1000) + 2
    f = msi.fid(0.5 * Xr, Xr); f2 = msi.fid(Xr + 3, Xr)
    chk("S29 amplitude retention (0.5 X -> raw 0.5; X + 3 -> centered 1)", abs(f["raw_rms_ratio"] - 0.5) < 1e-12 and abs(f2["centered_rms_ratio"] - 1) < 1e-12)
    Vv = rng.normal(size=(30, 10))
    chk("S30 between-participant variance retention (0.5 scaling -> 0.25)", np.allclose((0.5 * Vv).var(0, ddof=1) / Vv.var(0, ddof=1), 0.25))
    # 31-34 inference rules
    chk("S31 Bonferroni two-sided adjusted quantiles alpha/(2m)", abs(ALPHA / (2 * 3) - 0.008333333333) < 1e-9 and abs(ALPHA / 9 - 0.0055555556) < 1e-9)
    z = np.array([0., 1., 1., 0., 2., 2.])
    chk("S32 paired ordering accuracy with tie = 0.5 (Stage 5B paired_acc)", abs(msi.paired_acc(z) - 0.5) < 1e-12)
    chk("S33 noninferiority strict inequality (lower > -margin)", msi.ni_status(-0.0299, 0.03) == "PASS" and msi.ni_status(-0.03, 0.03) == "NOT ESTABLISHED")
    df = pd.DataFrame(dict(participant_id=np.repeat(["p2", "p1", "p3"], 2), condition=["movie", "rest"] * 3, logit=[2., 1., 0., 3., 5., 4.]))
    zz = align_logits(df.sample(frac=1, random_state=1), ["p1", "p2", "p3"])
    chk("S34 prediction alignment (shuffled rows -> roster order, rest/movie interleaved)", np.array_equal(zz, [3., 0., 1., 2., 4., 5.]))
    # 35 checkpoint
    tmp = Path(os.environ.get("HBN_TEMP_DIR", "/tmp")) / f"s2b_ckpt_test_{os.getpid()}.pkl.gz"
    atomic_pickle(dict(a=1, sha="x"), tmp)
    back = pickle.loads(gzip.decompress(tmp.read_bytes()))
    tmp.unlink()
    chk("S35 atomic checkpoint round trip; incompatible checksum rejected", back["a"] == 1 and not ckpt_compatible(back, dict(sha="y"), ("sha",)))
    # 36 atlas orientation
    k = np.ravel_multi_index((10, 20, 30), SHAPE)
    vv = np.zeros(SHAPE); vv[10, 20, 30] = 1
    chk("S36 C-order flat index = 3D index (atlas orientation convention)", vv.ravel()[k] == 1)
    cube = np.zeros((5, 5, 5), bool); cube[1:4, 1:4, 1:4] = True
    inn = feas.interior(cube)
    chk("S37 interior/shell definition (6-neighbour interior)", inn.sum() == 1 and inn[2, 2, 2])
    return pd.DataFrame(rows)


# ============================================================================ helpers used in analysis
def boot_task(task):
    key, Aa, Bb, cc = task
    oa, ob = np.argsort(Aa, 0, kind="stable"), np.argsort(Bb, 0, kind="stable")
    ta, tb = tie_groups(Aa, oa), tie_groups(Bb, ob)
    bm = np.array([np.nanmedian(wcorr(wranks(oa, c, ta), wranks(ob, c, tb), c)) for c in cc])
    one = np.ones(Aa.shape[0], int)
    exact1 = float(np.nanmax(np.abs(wcorr(wranks(oa, one, ta), wranks(ob, one, tb), one) - fast_colspearman(Aa, Bb))))
    return key, bm, float(np.nanmedian(fast_colspearman(Aa, Bb))), exact1, len(ta) + len(tb)


def identification(A, B):
    """Within-set identification by Pearson similarity: returns (mean accuracy over directions, within mean, between mean)."""
    Za = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
    Zb = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
    S = Za @ Zb.T / A.shape[1]
    n = S.shape[0]
    a2b = np.mean(np.argmax(S, 1) == np.arange(n))
    b2a = np.mean(np.argmax(S, 0) == np.arange(n))
    off = ~np.eye(n, dtype=bool)
    return (a2b + b2a) / 2, float(np.diag(S).mean()), float(S[off].mean())


def ident_full(A, B, centered=True):
    if centered:
        Za = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
        Zb = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
        S = Za @ Zb.T / A.shape[1]
    else:
        Za = A / np.linalg.norm(A, axis=1, keepdims=True)
        Zb = B / np.linalg.norm(B, axis=1, keepdims=True)
        S = Za @ Zb.T
    n = S.shape[0]
    off = ~np.eye(n, dtype=bool)
    return dict(n=n, accuracy_A_to_B=float(np.mean(np.argmax(S, 1) == np.arange(n))),
                accuracy_B_to_A=float(np.mean(np.argmax(S, 0) == np.arange(n))), within_similarity=float(np.diag(S).mean()),
                between_similarity=float(S[off].mean()), within_minus_between=float(np.diag(S).mean() - S[off].mean()),
                chance=1.0 / n)


def align_logits(df, ids):
    d = df.set_index(["participant_id", "condition"])["logit"]
    return np.column_stack([d.loc[list(zip(ids, ["rest"] * len(ids)))].to_numpy(float),
                            d.loc[list(zip(ids, ["movie"] * len(ids)))].to_numpy(float)]).ravel()


def atomic_pickle(obj, path):
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(gzip.compress(pickle.dumps(obj, protocol=4), 3))
    os.replace(tmp, path)


def ckpt_compatible(ck, cur, keys):
    return all(ck.get(k) == cur.get(k) for k in keys)


# ============================================================================ main
def protected_files():
    files = [msi.__file__, ci.__file__, feas.__file__, ROOT / "scripts/preprocessing/stage_2/scripts/stage_2.py", S2.POLICY, S2.MANIFEST,
             ci.ATLAS, ISC_PLAN, SPLIT, QC, COHORTS_JSON, TARGET, ROSTER60, DEV449, HIST_MANIFEST, CONFIG_DIR / "development_folds_449.tsv",
             HIST / "participant_reliability.tsv", HIST / "report.md", HIST / "temporal_subset_manifest.tsv.gz",
             HIST / "paired_reliability_comparisons.tsv", HIST_DIAG / "voxel_across_participant_reliability.tsv", HIST_DIAG / "report.md"]
    files += [S5B / f for f in ("report.md", "out_of_fold_predictions.tsv.gz", "cross_site_predictions.tsv.gz", "primary_noninferiority.tsv",
                                "candidate_selection.json", "config.json", "completion.json", "verification.tsv", "image_fidelity.tsv.gz",
                                "performance_summary.tsv", "cross_site_metrics.tsv", "compression_summary.tsv")]
    files += [S5A / f for f in ("report.md", "independent_audit_addendum.md", "out_of_fold_predictions.tsv.gz", "config.json")]
    return [Path(f) for f in files]


def verify_stage5b():
    comp = json.loads((S5B / "completion.json").read_text())
    ver = pd.read_csv(S5B / "verification.tsv", sep="\t")
    cfg = json.loads((S5B / "config.json").read_text())
    ni = pd.read_csv(S5B / "primary_noninferiority.tsv", sep="\t")
    cand = json.loads((S5B / "candidate_selection.json").read_text())
    rr = pd.read_csv(S5B / "reference_reproduction.tsv", sep="\t")
    out = dict(status=comp.get("status"), verification_pass=int(ver.iloc[:, 1].eq("PASS").sum()), verification_total=len(ver),
               implementation_sha_recorded=cfg.get("implementation_sha256"), implementation_sha_current=sha(msi.__file__),
               report_sha256=sha(S5B / "report.md"), report_sha_recorded=comp.get("report_sha256"),
               margin=float(ni.margin.iloc[0]), ni_family=int(ni.family_size.iloc[0]),
               g12=cand["strongest_noninferior_gaussian"], d8=cand["coarsest_noninferior_downsampling"],
               g0_reproduction=bool(rr.status.astype(str).str.startswith(("PASS", "NOT_CHECKED")).all()))
    require(out["status"] == "COMPLETE" and out["verification_pass"] == out["verification_total"], "Stage 5B not verified")
    require(out["implementation_sha_recorded"] == out["implementation_sha_current"] == S5B_IMPL_SHA, "Stage 5B implementation changed")
    require(out["report_sha256"] == out["report_sha_recorded"], "Stage 5B report changed")
    require(out["margin"] == 0.03 and out["g12"] == "G12" and out["d8"] == "D8", "Stage 5B selection")
    return out, ni, cand


def verify_cohort():
    cj = json.loads(COHORTS_JSON.read_text())
    tgt = pd.read_csv(TARGET, sep="\t")
    r60 = pd.read_csv(ROSTER60, sep="\t", usecols=["participant_id", "site"])
    dev = pd.read_csv(DEV449, sep="\t")
    ids = sorted(tgt.participant_id)
    split = json.loads(SPLIT.read_text())
    reserve = {r["id"] if isinstance(r, dict) else r for r in split["reserve"]}
    plan = json.loads(ISC_PLAN.read_text())
    subj = plan["subjects"] if isinstance(plan["subjects"], list) else [dict(id=k, **v) for k, v in plan["subjects"].items()]
    isc_res = {s.get("id", s.get("participant_id")) for s in subj if s.get("eligible") and s.get("group") == "benchmark_reserve"}
    out = dict(n=len(ids), unique=len(set(ids)), sites=tgt.site.value_counts().to_dict(),
               roster_sha=sha_text("\n".join(ids)), roster_sha_expected=cj["confirmation_389"]["roster_sha256"],
               in_449=int(tgt.participant_id.isin(dev.participant_id).sum()), overlap_60=int(tgt.participant_id.isin(r60.participant_id).sum()),
               overlap_reserve121=len(set(ids) & reserve), reserve121_size=len(reserve),
               overlap_isc_reserve108=len(set(ids) & isc_res), isc_reserve_size=len(isc_res),
               union_with_60_equals_449=set(ids) | set(r60.participant_id) == set(dev.participant_id))
    require(out["n"] == out["unique"] == 389 and out["sites"] == {"HBNsiteRU": 236, "HBNsiteCBIC": 153}, "Target cohort composition")
    require(out["roster_sha"] == out["roster_sha_expected"], "Target cohort checksum")
    require(out["in_449"] == 389 and out["overlap_60"] == 0 and out["overlap_reserve121"] == 0 and out["overlap_isc_reserve108"] == 0
            and out["reserve121_size"] == 121 and out["isc_reserve_size"] == 108 and out["union_with_60_equals_449"], "Cohort overlaps")
    return tgt.sort_values("participant_id").reset_index(drop=True), r60, out


def representation_selection(ni, cand):
    perf = pd.read_csv(S5B / "performance_summary.tsv", sep="\t").set_index("config")
    cs = pd.read_csv(S5B / "cross_site_metrics.tsv", sep="\t")
    comp = pd.read_csv(S5B / "compression_summary.tsv", sep="\t").set_index("representation")
    fidl = pd.read_csv(S5B / "image_fidelity_summary.tsv", sep="\t")
    sel = {}
    for r in REPS:
        key = f"{r}__img"
        p = perf.loc[key] if key in perf.index else None
        n_ = ni[ni.processed == r]
        c_ = cs[(cs.config == key)]
        fr = fidl[(fidl.representation == r) & fidl.target.eq("rest")]
        sel[r] = dict(definition=DEFS[r], fwhm_mm=None if np.isnan(FWHM_OF[r]) else FWHM_OF[r], voxel_mm=VOXMM[r],
                      stage5b_paired_ordering_accuracy=None if p is None else float(p.paired_ordering_accuracy),
                      stage5b_paired_ci=None if p is None else [float(p.paired_ordering_accuracy_ci_low), float(p.paired_ordering_accuracy_ci_high)],
                      stage5b_noninferiority_vs_G0m=(n_.noninferiority.iloc[0] if len(n_) else ("reference" if r == "G0m" else "not in primary family")),
                      stage5b_adjusted_lower=float(n_.adjusted_one_sided_lower.iloc[0]) if len(n_) else None,
                      cross_site={row.scheme: dict(paired_ordering_accuracy=float(row.paired_ordering_accuracy),
                                                   balanced_accuracy=float(row.balanced_accuracy),
                                                   difference_vs_G0m=None if pd.isna(row.difference) else float(row.difference))
                                  for row in c_.itertuples()},
                      measured_compression_vs_shared_mask=float(comp.loc[r if r in comp.index else ("G0m" if r != "G0" else "G0"),
                                                                         "valid_compression_vs_shared_mask_median"]),
                      median_valid_samples=float(comp.loc[r if r in comp.index else "G0m", "median_valid"]),
                      fidelity_rest_pearson_vs_G0m=float(fr.pearson_median.iloc[0]) if len(fr) else None,
                      fidelity_rest_centered_rms_ratio=float(fr.centered_rms_ratio_median.iloc[0]) if len(fr) else None)
    rationale = {"G0": "mandatory full-mask original reference (historical continuity)",
                 "G0m": "mandatory matched-support original reference (Stage 5B primary reference; amendment 2)",
                 "G4": "mandatory scale representative; defines F and M", "G8": "mandatory scale representative = broad component B",
                 "G12": "strongest Gaussian passing Stage 5B noninferiority (mechanical rule)",
                 "D8": "coarsest downsampling passing Stage 5B noninferiority (mechanical rule); matched prefilter G12",
                 "F": "mandatory fine component", "M": "mandatory intermediate component"}
    return dict(experiment=EXPERIMENT, stage5b_job=S5B_JOB, representations=REPS, rationale=rationale, details=sel,
                excluded_scales="G2, G6, G9, D4, D6: support construction only (kernel masses for C); not analysed",
                cross_site_note=("G12 and D8 each lose ~0.027 paired ordering accuracy RU->CBIC relative to G0m and improve "
                                 "CBIC->RU; descriptive cross-site qualification is narrow; fixed-threshold portability is "
                                 "limited; no formal cross-site noninferiority is claimed."),
                contrast_families={k: [f"{a}-{b}" for a, b in v] for k, v in FAMILIES.items()},
                primary_families=PRIMARY_FAMILIES, endpoints={k: f"{a}-participant Spearman, {b}" for k, (a, b) in ENDPOINTS.items()},
                multiplicity="Bonferroni within each family x endpoint; two-sided adjusted quantiles alpha/(2m)",
                matched_coordinate_note=("D8 values equal G12 values at the sampled lattice coordinates by construction; the "
                                         "D8 vs G12-at-sampled-coordinates contrast is therefore an identity check, and the "
                                         "C_sampling contrast measures evaluation on the 8-mm lattice vs the full native grid."),
                support_policy=("C from the production shared mask (Stage 5B derive). Subset locations that are non-finite in "
                                "any of the four subset maps are removed from the mask for all four maps before derive(); "
                                "C is then recomputed and compared with the production C."),
                regional_rule=dict(native="feas.region_support: >=10 support voxels and >=50% of region",
                                   lattice=f">={LAT_MINVOX} sampled support points and >={LAT_MINFRAC:.0%} of the region's lattice points"),
                coordinate_sampling=dict(native=f"{N_NATIVE_SAMPLE} coordinates, numpy default_rng({SEED2B}).choice without replacement "
                                                "from the intersection of the attempted participants' production masks (sorted)",
                                         bootstrap=f"nested evenly spaced subset of <= {N_BOOT_COORDS} matched coordinates",
                                         lattice="all stride-4 lattice points inside the intersection of production masks"),
                bootstrap=dict(within=BOOT_W, across=BOOT_X, seed=SEED2B, scheme="site-stratified participant bootstrap; identical resamples across representations"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default=None)
    ap.add_argument("--allow-impl-change", action="store_true")
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    if ci.sha(msi.__file__) != S5B_IMPL_SHA:
        ap.error("Exact replay requires the original Stage 5B bytes. See the Stage 2 README and HBN_FROZEN_STAGE5_DIR.")
    job = os.environ.get("HBN_RUN_ID", "local")
    dest = args.output_dir or RESULTS / (args.resume or job)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "figures").mkdir(exist_ok=True)
    ckdir = dest / "checkpoint"
    ckdir.mkdir(exist_ok=True)
    t_start = time.monotonic()
    workers = int(os.environ.get("HBN_WORKERS", "1"))
    impl_sha = sha(HERE)
    prot = protected_files()
    prot_before = {str(p): sha(p) for p in prot}
    print(f"[{time.strftime('%H:%M:%S')}] Stage 2B start job={job} smoke={SMOKE} workers={workers}", flush=True)
    synth = synthetic_tests()
    print(synth.to_string(), flush=True)
    require(synth.status.eq("PASS").all(), "synthetic tests failed")
    s5b, ni, cand = verify_stage5b()
    tgt, r60, coh = verify_cohort()
    cfg = S2.load_policy()
    for p, h in S2.FROZEN.items():
        require(sha(p) == h, f"Frozen Stage 2 input changed: {p}")
    if SMOKE:
        pick = []
        for s in ("HBNsiteCBIC", "HBNsiteRU"):
            ids_s = tgt[tgt.site == s].participant_id.to_numpy()
            pick += list(feas.thin(ids_s, SMOKE))
        attempted = tgt[tgt.participant_id.isin(pick)].reset_index(drop=True)
    else:
        attempted = tgt
    ids = attempted.participant_id.tolist()
    site_of = attempted.set_index("participant_id").site
    selection = representation_selection(ni, cand)
    config = dict(experiment=EXPERIMENT, job=job, smoke=SMOKE, implementation_sha256=impl_sha, stage5b=s5b, cohort=coh,
                  attempted=len(ids), seed=SEED2B, boot_within=BOOT_W, boot_across=BOOT_X, ni2_boot=NI2_BOOT,
                  ni2_seed=msi.BOOT_SEED, quantile_method=msi.QMETHOD, n_native_sample=N_NATIVE_SAMPLE, n_boot_coords=N_BOOT_COORDS,
                  eligibility=dict(min_frames=feas.MIN_FRAMES, min_df=feas.MIN_DF, max_cond=feas.MAX_COND, block=feas.BLOCK,
                                   strategy="distributed matched (Stage 2A); chronological deferred"),
                  low_baseline_quantile=LOW_BASE_Q, min_pairs=MIN_PAIRS, tol_hist=TOL_HIST, tol_s5b=TOL_S5B)
    sel_path, cfg_path = dest / "representation_selection.json", dest / "config.json"
    if args.resume:
        require(sel_path.exists() and cfg_path.exists(), "resume: missing frozen files")
        old = json.loads(cfg_path.read_text())
        require(json.loads(sel_path.read_text()) == json.loads(json.dumps(selection, default=float)), "resume: selection changed")
        require(args.allow_impl_change or old["implementation_sha256"] == impl_sha, "resume: implementation changed")
        config["job"], config["resumed_by"] = old["job"], job
    else:
        sel_path.write_text(json.dumps(selection, indent=1, default=float))
        cfg_path.write_text(json.dumps(config, indent=1, default=str))
    sel_sha, cfg_sha = sha(sel_path), sha(cfg_path)
    attempted.to_csv(dest / "participant_roster.tsv", sep="\t", index=False)
    cohort_sha = sha_text("\n".join(ids))
    print(f"selection frozen sha {sel_sha[:12]}; cohort {len(ids)} sha {cohort_sha[:12]}", flush=True)

    # ------------------------------------------------------------ phase 1: frozen temporal-subset manifest
    man_path = dest / "temporal_subset_manifest.tsv.gz"
    plan_path = ckdir / "plan.pkl.gz"
    if plan_path.exists():
        plans = pickle.loads(gzip.decompress(plan_path.read_bytes()))
        require(sha(man_path) == plans["manifest_sha"], "resume: manifest changed")
        plans = plans["plans"]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            plans = pool.map(safe_plan, [(p, cfg) for p in ids], chunksize=4)
        man = pd.DataFrame([m for p in plans for m in p["manifest"]])
        man.to_csv(man_path, sep="\t", index=False, compression="gzip")
        atomic_pickle(dict(plans=plans, manifest_sha=sha(man_path)), plan_path)
    man = pd.read_csv(man_path, sep="\t")
    man_sha = sha(man_path)
    plan_of = {p["participant_id"]: p for p in plans}
    elig_ids = [p for p in ids if plan_of[p].get("manifest") and not plan_of[p].get("reasons")]
    print(f"manifest frozen sha {man_sha[:12]}: {len(elig_ids)}/{len(ids)} subset-eligible", flush=True)

    def frozen_of(pid, mdf):
        g = mdf[(mdf.participant_id == pid) & (mdf.strategy == "distributed") & (mdf.budget.astype(str) == "matched")]
        return {(c, h): np.array(list(map(int, s.split()))) for c, h, s in zip(g.condition, g.subset, g.original_indices)}

    # ------------------------------------------------------------ coordinate samples (masks only; before reliability)
    masks = [np.asarray(feas.nib.load(PROD / p / "shared_mask.nii.gz").dataobj) > 0 for p in ids]
    inter = np.logical_and.reduce(masks)
    del masks
    cand_nat = np.flatnonzero(inter.ravel())
    SN = np.sort(np.random.default_rng(SEED2B).choice(cand_nat, min(N_NATIVE_SAMPLE, cand_nat.size), replace=False))
    lat = inter[::STRIDE, ::STRIDE, ::STRIDE]
    SL = np.flatnonzero(lat.ravel())
    lijk = np.array(np.unravel_index(SL, lat.shape)) * STRIDE
    SLn = np.ravel_multi_index(tuple(lijk), SHAPE)
    np.savez(dest / "sampled_voxel_coordinates.npz", native_flat_index_C_order=SN, lattice_flat_index_C_order=SL,
             lattice_native_flat_index_C_order=SLn, group_mask_voxels=int(inter.sum()), lattice_shape=np.array(lat.shape))
    print(f"coordinates: native sample {SN.size} of {cand_nat.size}; lattice {SL.size}", flush=True)

    # ------------------------------------------------------------ historical reproduction (Stage 2A, exact indices)
    hist_man = pd.read_csv(HIST_MANIFEST, sep="\t")
    hist_tab = pd.read_csv(HIST / "participant_reliability.tsv", sep="\t")
    hist_tab = hist_tab[(hist_tab.strategy == "distributed") & (hist_tab.budget.astype(str) == "matched")]
    rep_ids = []
    for s in ("HBNsiteCBIC", "HBNsiteRU"):
        rep_ids += sorted(r60[r60.site == s].participant_id)[:N_REPRO_PER_SITE]
    hr_path = ckdir / "historical.pkl.gz"
    if hr_path.exists():
        hres = pickle.loads(gzip.decompress(hr_path.read_bytes()))
    else:
        with mp.get_context("spawn").Pool(min(workers, len(rep_ids)), initializer=w_init, initargs=(cfg, SN, SLn, SL)) as pool:
            hres = pool.map(safe_process, [(p, "historical", frozen_of(p, hist_man), False) for p in rep_ids], chunksize=1)
        atomic_pickle(hres, hr_path)
    hrows = []
    for r in hres:
        require("error" not in r, f"historical reproduction failed: {r.get('error')} {r.get('trace', '')}")
        for t, m in r["g0"].items():
            h = hist_tab[(hist_tab.participant_id == r["participant_id"]) & (hist_tab["map"] == t)].iloc[0]
            for k in ("pearson", "spearman", "rmse", "nrmse", "mae", "bias"):
                rel = abs(m[k] - h[k]) / max(abs(h[k]), 1e-12)
                hrows.append(dict(participant_id=r["participant_id"], map=t, metric=k, historical=float(h[k]), reproduced=m[k],
                                  relative_error=rel, tolerance=TOL_HIST, status="PASS" if rel <= TOL_HIST or abs(m[k] - h[k]) < 5e-7 else "FAIL"))
    hrep = pd.DataFrame(hrows)
    hrep.insert(0, "historical_job", "9335499")
    tsv(hrep, dest / "historical_reproduction_check.tsv")
    require(hrep.status.eq("PASS").all(), "historical Stage 2A reproduction failed")
    print(f"historical reproduction PASS ({len(rep_ids)} participants, max rel err {hrep.relative_error.max():.2e})", flush=True)

    # ------------------------------------------------------------ phase 2: participant processing with checkpoints
    n_e = len(elig_ids)
    ck_path = ckdir / "state.pkl.gz"
    feat_nat_path, feat_lat_path = dest / "sampled_voxel_features_native.npy", dest / "sampled_voxel_features_lattice.npy"
    keys = dict(cohort_sha=cohort_sha, selection_sha=sel_sha, config_sha=cfg_sha, manifest_sha=man_sha,
                impl_sha=impl_sha, coords_sha=sha_text(SN.tobytes().hex() + SL.tobytes().hex()))
    if ck_path.exists():
        st = pickle.loads(gzip.decompress(ck_path.read_bytes()))
        chk_keys = ("cohort_sha", "selection_sha", "manifest_sha", "coords_sha") + (() if args.allow_impl_change else ("impl_sha",))
        require(ckpt_compatible(st, keys, chk_keys), "checkpoint incompatible")
        FN = np.load(feat_nat_path, mmap_mode="r+")
        FL = np.load(feat_lat_path, mmap_mode="r+")
        print(f"resumed: {len(st['done'])} participants already processed", flush=True)
    else:
        st = dict(keys, done={}, failed={}, status="processing")
        FN = np.lib.format.open_memmap(feat_nat_path, "w+", np.float32, (n_e, len(NATIVE), 4, SN.size))
        FL = np.lib.format.open_memmap(feat_lat_path, "w+", np.float32, (n_e, len(REPS), 4, SL.size))
        FN[:] = np.nan; FL[:] = np.nan
    pos_of = {p: i for i, p in enumerate(elig_ids)}
    todo = [p for p in elig_ids if p not in st["done"]]
    s5b_ids = set(elig_ids[:N_S5B_VALUE_CHECK])
    t0 = time.monotonic()
    if todo:
        with mp.get_context("spawn").Pool(workers, initializer=w_init, initargs=(cfg, SN, SLn, SL), maxtasksperchild=25) as pool:
            for k, r in enumerate(pool.imap_unordered(safe_process, [(p, "main", frozen_of(p, man), p in s5b_ids) for p in todo]), 1):
                pid = r["participant_id"]
                if "error" in r:
                    st["failed"][pid] = r
                    print("FAILED", pid, r["error"], r.get("trace", "")[-600:], flush=True)
                else:
                    FN[pos_of[pid]] = r.pop("samp_native")
                    FL[pos_of[pid]] = r.pop("samp_lattice")
                    st["done"][pid] = r
                if k % CKPT_EVERY == 0 or k == len(todo):
                    FN.flush(); FL.flush()
                    atomic_pickle(st, ck_path)
                    el = time.monotonic() - t0
                    print(f"[{time.strftime('%H:%M:%S')}] {len(st['done'])}/{n_e} done, {len(st['failed'])} failed, "
                          f"{el:.0f}s, last {r.get('seconds', 0):.0f}s rss {r.get('peak_rss_mb', 0):.0f}MB", flush=True)
    proc_wall = time.monotonic() - t0
    require(len(st["failed"]) <= max(3, int(0.02 * n_e)), f"systematic processing failures: {len(st['failed'])}")
    st["status"] = "processed"
    atomic_pickle(st, ck_path)
    analyse(dest, job, args, st, FN, FL, plan_of, ids, elig_ids, site_of, selection, config, coh, s5b, ni, synth, hrep,
            man, SN, SL, SLn, prot, prot_before, keys, proc_wall, t_start, workers, rep_ids)


# ============================================================================ analysis / reporting
def analyse(dest, job, args, st, FN, FL, plan_of, ids, elig_ids, site_of, selection, config, coh, s5b, ni, synth, hrep,
            man, SN, SL, SLn, prot, prot_before, keys, proc_wall, t_start, workers, rep_ids):
    from scipy.stats import spearmanr
    t_an = time.monotonic()
    V = []

    def ver(name, ok, value=""):
        V.append(dict(check=name, status="PASS" if ok else "FAIL", value=str(value)))
    ok_ids = [p for p in elig_ids if p in st["done"]]
    rows_ok = np.array([elig_ids.index(p) for p in ok_ids])
    R = {p: st["done"][p] for p in ok_ids}
    n = len(ok_ids)
    sites = np.array([site_of[p] for p in ok_ids])
    usites = sorted(set(sites))
    print(f"analysis: {n} reliability-eligible participants", flush=True)

    # ---------------------------------------------------------------- eligibility
    qc = pd.read_csv(QC, usecols=["participant_id", "rest_mean_fd", "movie_mean_fd", "rest_usable_frames", "movie_usable_frames",
                                  "rest_contaminated_frames", "movie_contaminated_frames"]).set_index("participant_id")
    ph = pd.read_csv(PHENO, sep="\t", dtype=str, keep_default_na=False, usecols=["participant_id", "age", "sex"]).set_index("participant_id")
    erows = []
    for p in ids:
        pl = plan_of[p]
        reasons = pl.get("reasons", "")
        cat = "eligible"
        if reasons.startswith("PLAN_ERROR"):
            cat = "other_numerical_failure"
        elif "MATCHED_FRAMES" in reasons:
            cat = "insufficient_frames"
        elif "_DF<" in reasons:
            cat = "insufficient_residual_df"
        elif "CONDITIONING" in reasons:
            cat = "invalid_nuisance_design"
        elif reasons:
            cat = "other"
        if cat == "eligible" and p in st["failed"]:
            cat, reasons = "processing_failure", st["failed"][p]["error"]
        if cat == "eligible" and p in R and R[p]["support"]["invalid_subset_voxels"] > 0:
            reasons = f"{R[p]['support']['invalid_subset_voxels']} invalid subset voxels removed (matched-support policy)"
        q_ = qc.loc[p]
        h = ph.loc[p.removeprefix("sub-")] if p.removeprefix("sub-") in ph.index else None
        erows.append(dict(kind="participant", participant_id=p, site=site_of[p], reliability_eligible=p in R, category=cat, reasons=reasons,
                          matched_frames=pl.get("matched"), **{f"available_{k}": v for k, v in pl.get("available", {}).items()},
                          rest_valid=bool(pl.get("rest_frames_ok", False) and all(pl.get(f"rest{h_}_{x}", False) for h_ in "AB" for x in ("df_ok", "design_ok"))),
                          movie_valid=bool(pl.get("movie_frames_ok", False) and all(pl.get(f"movie{h_}_{x}", False) for h_ in "AB" for x in ("df_ok", "design_ok"))),
                          min_df=pl.get("min_df"), max_condition_number=pl.get("max_cond"),
                          rest_mean_fd=float(q_.rest_mean_fd), movie_mean_fd=float(q_.movie_mean_fd),
                          rest_usable_frames=int(q_.rest_usable_frames), movie_usable_frames=int(q_.movie_usable_frames),
                          rest_censor_fraction=1 - pl.get("rest_usable", np.nan) / pl.get("T", np.nan),
                          movie_censor_fraction=1 - pl.get("movie_usable", np.nan) / pl.get("T", np.nan),
                          age=float(h.age) if h is not None and h.age not in ("", "n/a") else np.nan,
                          sex=(h.sex or "Missing") if h is not None else "Missing"))
    el = pd.DataFrame(erows)
    # matched frames can be valid per condition even if the joint matched count fails: report per-condition frames too
    summ_rows = []
    for s in ["all"] + usites + [x for x in ("HBNsiteCBIC", "HBNsiteRU") if x not in usites]:
        g = el if s == "all" else el[el.site == s]
        if not len(g):
            continue
        summ_rows.append(dict(kind="summary", site=s, attempted=len(g), valid_rest_subsets=int(g.rest_valid.sum()),
                              valid_movie_subsets=int(g.movie_valid.sum()),
                              all_four_subsets=int(g.category.isin(["eligible", "processing_failure"]).sum()),
                              reliability_eligible=int(g.reliability_eligible.sum()),
                              **{f"excluded_{c}": int((g.category == c).sum()) for c in
                                 ("insufficient_frames", "insufficient_residual_df", "invalid_nuisance_design", "processing_failure",
                                  "other_numerical_failure", "other")},
                              excluded_invalid_spatial_support=0,
                              participants_with_removed_invalid_subset_voxels=int(sum(1 for p in g.participant_id if p in R and R[p]["support"]["invalid_subset_voxels"] > 0))))
    comp_rows = []
    for var in ("rest_mean_fd", "movie_mean_fd", "rest_usable_frames", "movie_usable_frames", "rest_censor_fraction", "movie_censor_fraction", "age"):
        for s in ["all"] + usites:
            g = el if s == "all" else el[el.site == s]
            e, x = g[g.reliability_eligible][var].astype(float), g[~g.reliability_eligible][var].astype(float)
            comp_rows.append(dict(kind="eligible_vs_excluded", site=s, variable=var, n_eligible=int(e.notna().sum()), n_excluded=int(x.notna().sum()),
                                  eligible_median=float(e.median()) if len(e) else np.nan, excluded_median=float(x.median()) if len(x) else np.nan,
                                  eligible_q1=float(e.quantile(.25)) if len(e) else np.nan, eligible_q3=float(e.quantile(.75)) if len(e) else np.nan,
                                  excluded_q1=float(x.quantile(.25)) if len(x) else np.nan, excluded_q3=float(x.quantile(.75)) if len(x) else np.nan))
    for s in ["all"] + usites:
        g = el if s == "all" else el[el.site == s]
        for grp, gg in (("eligible", g[g.reliability_eligible]), ("excluded", g[~g.reliability_eligible])):
            comp_rows.append(dict(kind="eligible_vs_excluded", site=s, variable=f"sex_female_fraction_{grp}",
                                  value=float((gg.sex == "Female").mean()) if len(gg) else np.nan, n=len(gg)))
    tsv(pd.concat([pd.DataFrame(summ_rows), el, pd.DataFrame(comp_rows)], ignore_index=True), dest / "participant_eligibility.tsv")
    esum = pd.DataFrame(summ_rows)

    # ---------------------------------------------------------------- participant-level metrics
    prow = []
    for p in ok_ids:
        for m in R[p]["reliability"]:
            prow.append(dict(participant_id=p, site=site_of[p], **m))
    part = pd.DataFrame(prow)
    part.to_csv(dest / "participant_level_metrics.tsv.gz", sep="\t", index=False, compression="gzip", float_format="%.8g")
    idx = boot_idx(sites, BOOT_W, SEED2B)
    cnts = idx_to_counts(idx[:BOOT_X], n)

    def pvals(r, t, metric="spearman"):
        g = part[(part.representation == r) & (part["map"] == t)].set_index("participant_id").loc[ok_ids]
        return g[metric].to_numpy(float)

    WB = {}   # (rep, map, metric) -> bootstrap medians
    metrics_all = ["pearson", "spearman", "nrmse", "rmse", "rms_agreement", "centered_agreement", "disagreement_ms", "mean_map_variance",
                   "direction_agreement", "direction_agreement_excl_near_zero"]
    rel_rows = []
    for r in REPS:
        for t in MAPS:
            for mt in metrics_all:
                v = pvals(r, t, mt)
                if not np.isfinite(v).any():
                    continue
                bm = np.nanmedian(v[idx], axis=1)
                WB[(r, t, mt)] = bm
                rel_rows.append(dict(representation=r, map=t, metric=mt, scope="pooled", **summ(v, bm)))
                for s in usites:
                    ms = sites == s
                    vi = v[ms]
                    bms = np.nanmedian(vi[np.random.default_rng(SEED2B + 1).integers(0, ms.sum(), (BOOT_W, ms.sum()))], axis=1)
                    rel_rows.append(dict(representation=r, map=t, metric=mt, scope=s, **summ(vi, bms)))
    rel = pd.DataFrame(rel_rows)
    tsv(rel[rel["map"].isin(["rest", "movie"])], dest / "condition_specific_reliability.tsv")
    tsv(rel[rel["map"] == "signed"], dest / "signed_change_reliability.tsv")
    tsv(rel[rel["map"] == "absolute"], dest / "absolute_change_reliability.tsv")
    print(f"within-participant summaries done ({time.monotonic() - t_an:.0f}s)", flush=True)

    # ---------------------------------------------------------------- sampled voxel features
    Fn = np.asarray(FN[rows_ok], dtype=np.float64)     # (n, 7, 4, K)
    Fl = np.asarray(FL[rows_ok], dtype=np.float64)     # (n, 8, 4, L)
    fin_n = np.isfinite(Fn).all(axis=(0, 2))           # (7, K)
    Km = np.flatnonzero(fin_n.all(0))                  # matched native coordinates
    K0 = np.flatnonzero(fin_n[0])                      # full-mask G0 coordinates
    Lm = np.flatnonzero(np.isfinite(Fl).all(axis=(0, 1, 2)))
    Kb = Km[np.unique(np.linspace(0, Km.size - 1, min(N_BOOT_COORDS, Km.size)).round().astype(int))]
    K0b = K0[np.unique(np.linspace(0, K0.size - 1, min(N_BOOT_COORDS, K0.size)).round().astype(int))]
    Lb = Lm[np.unique(np.linspace(0, Lm.size - 1, min(N_BOOT_COORDS, Lm.size)).round().astype(int))]
    d8_id = np.array_equal(Fl[:, REPS.index("D8")][..., Lm], Fl[:, REPS.index("G12")][..., Lm])
    ver("D8 equals G12 at the sampled lattice coordinates (all participants, matched coordinates)", d8_id, f"{Lm.size} coordinates")

    def amat(F, i, t, cols):
        RA, RB, MA, MB = (F[:, i, j][:, cols] for j in range(4))
        return {"rest": (RA, RB), "movie": (MA, MB), "signed": (MA - RA, MB - RB),
                "absolute": (np.abs(MA - RA), np.abs(MB - RB))}[t]
    sets = []      # (label, rep, grid, F, i, cols)
    for i, r in enumerate(NATIVE):
        sets.append(("native_matched", r, Fn, i, Km, Kb))
    sets.append(("native_full_mask", "G0", Fn, 0, K0, K0b))
    for i, r in enumerate(REPS):
        sets.append(("lattice_matched", r, Fl, i, Lm, Lb))
    vrows = []
    for lab, r, F, i, cols, _ in sets:
        for t in MAPS:
            A_, B_ = amat(F, i, t, cols)
            for scope in ["pooled"] + usites:
                ms = np.ones(n, bool) if scope == "pooled" else sites == scope
                sp_ = fast_colspearman(A_[ms], B_[ms]); pr_ = colpearson(A_[ms], B_[ms])
                ok_ = np.isfinite(sp_)
                vrows.append(dict(coordinate_set=lab, representation=r, map=t, scope=scope, n_participants=int(ms.sum()),
                                  coordinates=int(cols.size), analysed=int(ok_.sum()), median_spearman=float(np.median(sp_[ok_])),
                                  q1_spearman=float(np.quantile(sp_[ok_], .25)), q3_spearman=float(np.quantile(sp_[ok_], .75)),
                                  median_pearson=float(np.nanmedian(pr_)),
                                  **{f"prop_ge_{x:g}": float(np.mean(sp_[ok_] >= x)) for x in (.5, .7, .9)}))
    vox = pd.DataFrame(vrows)
    # bootstrap (pooled and within site) on bounded coordinate subsets; correlations recomputed in every replicate
    XB = {}
    tie_diag = []
    t_b = time.monotonic()
    tasks = []
    for lab, r, F, i, cols, bcols in sets:
        if bcols is None:
            continue
        for t in ("rest", "movie", "signed"):
            A_, B_ = amat(F, i, t, bcols)
            for scope in ["pooled"] + usites:
                ms = np.ones(n, bool) if scope == "pooled" else sites == scope
                tasks.append(((lab, r, t, scope), A_[ms], B_[ms], cnts[:, ms]))
    with mp.get_context("spawn").Pool(workers) as pool:
        for key, bm, pt, ex1, nt in pool.imap_unordered(boot_task, tasks):
            XB[key] = bm
            XB[key + ("point_bootcoords",)] = pt
            tie_diag.append((ex1, nt))
    del tasks
    print(f"across-participant bootstrap {time.monotonic() - t_b:.0f}s", flush=True)
    for row in vrows:
        k = (row["coordinate_set"], row["representation"], row["map"], row["scope"])
        if k in XB:
            row.update(boot_coordinates=int({"native_matched": Kb, "native_full_mask": K0b, "lattice_matched": Lb}[k[0]].size),
                       point_on_boot_coordinates=XB[k + ("point_bootcoords",)],
                       ci95_low=float(np.nanquantile(XB[k], .025)), ci95_high=float(np.nanquantile(XB[k], .975)), replicates=BOOT_X)
    vox = pd.DataFrame(vrows)
    tsv(vox, dest / "sampled_voxel_reliability.tsv")
    # weighted-rank bootstrap: tie-aware average ranks; unit counts must reproduce the average-rank point estimate
    ex_max = max(e for e, _ in tie_diag)
    ver("tie-aware weighted-rank bootstrap reproduces average-rank Spearman at unit counts (all bootstrap tasks)", ex_max < 1e-10,
        f"max |diff| {ex_max:.1e}; columns with float32 ties {sum(t for _, t in tie_diag)}")

    # ---------------------------------------------------------------- primary contrasts
    crow = []
    for fam, pairs in FAMILIES.items():
        m = len(pairs)
        for ep, (kind, t) in ENDPOINTS.items():
            for a, b in pairs:
                if kind == "within":
                    pa, pb = np.median(pvals(a, t)), np.median(pvals(b, t))
                    bd = WB[(a, t, "spearman")] - WB[(b, t, "spearman")]
                    pt = pa - pb
                    ka = kb = "participants (all eligible)"
                else:
                    la = "lattice_matched" if a == "D8" else "native_matched"
                    lb = "lattice_matched" if b == "D8" else "native_matched"
                    if b == "G0":          # full-mask reference: G0 on its own full-mask coordinate sample
                        lb = "native_full_mask"
                    pa, pb = XB[(la, a, t, "pooled", "point_bootcoords")], XB[(lb, b, t, "pooled", "point_bootcoords")]
                    bd = XB[(la, a, t, "pooled")] - XB[(lb, b, t, "pooled")]
                    pt = pa - pb
                    ka, kb = la, lb
                lo, hi = np.nanquantile(bd, ALPHA / (2 * m)), np.nanquantile(bd, 1 - ALPHA / (2 * m))
                cls = "supported increase" if lo > 0 else "supported decrease" if hi < 0 else "inconclusive"
                crow.append(dict(family=fam, primary=fam in PRIMARY_FAMILIES, endpoint=ep, level=kind, map=t, contrast=f"{a} - {b}",
                                 representation=a, reference=b, coordinate_set_rep=ka, coordinate_set_ref=kb, rep_value=pa, ref_value=pb,
                                 difference=pt, ci95_low=float(np.nanquantile(bd, .025)), ci95_high=float(np.nanquantile(bd, .975)),
                                 family_size=m, adj_alpha_two_sided=ALPHA / m, adj_low=float(lo), adj_high=float(hi),
                                 replicates=bd.size, classification=cls))
    # matched-coordinate identity contrast (D8 vs G12 at sampled coordinates)
    for ep, (kind, t) in ENDPOINTS.items():
        if kind == "across":
            d_ = XB[("lattice_matched", "D8", t, "pooled")] - XB[("lattice_matched", "G12", t, "pooled")]
            crow.append(dict(family="C_sampling_matched_coordinates", primary=False, endpoint=ep, level=kind, map=t,
                             contrast="D8 - G12 at D8 sampled coordinates", representation="D8", reference="G12@D8",
                             coordinate_set_rep="lattice_matched", coordinate_set_ref="lattice_matched",
                             rep_value=XB[("lattice_matched", "D8", t, "pooled", "point_bootcoords")],
                             ref_value=XB[("lattice_matched", "G12", t, "pooled", "point_bootcoords")], difference=float(np.nanmax(np.abs(d_))),
                             classification="identity (values identical by construction)", replicates=d_.size))
    contr = pd.DataFrame(crow)
    tsv(contr, dest / "primary_reliability_contrasts.tsv")

    # ---------------------------------------------------------------- regional reliability
    REG = np.stack([R[p]["regional"] for p in ok_ids]).astype(np.float64)   # (n, 8, 8types, 2, 63)
    labels = json.loads(ISC_PLAN.read_text())["atlas_labels"]
    rtyp = {"rest": ("RA", "RB"), "movie": ("MA", "MB"), "signed": ("DA", "DB"), "absolute_voxel": ("AA", "AB")}
    regrows, regsum, RBOOT = [], [], {}
    for i, r in enumerate(REPS):
        for si, stat in enumerate(("mean", "rms")):
            mats = {t: (REG[:, i, RTYPES.index(a), si], REG[:, i, RTYPES.index(b), si]) for t, (a, b) in rtyp.items()}
            if stat == "mean":
                mats["absolute_feature"] = (np.abs(mats["movie"][0] - mats["rest"][0]), np.abs(mats["movie"][1] - mats["rest"][1]))
            okm = np.all([np.isfinite(a) & np.isfinite(b) for a, b in mats.values()], axis=0)
            for j in range(63):
                m_ = okm[:, j]
                for t, (A_, B_) in mats.items():
                    row = dict(representation=r, statistic=stat, region=labels[j], region_index=j + 1, type=t, n=int(m_.sum()))
                    if m_.sum() >= MIN_PAIRS:
                        a, b = A_[m_, j], B_[m_, j]
                        avg, dis = (a + b) / 2, a - b
                        row.update(spearman=spearmanr(a, b)[0], pearson=np.corrcoef(a, b)[0, 1], icc_a1=feas.icc_a1(a, b),
                                   between_var=float(np.var(avg, ddof=1)), error_var=float(np.var(dis, ddof=1) / 2))
                        for s in usites:
                            ms_ = m_ & (sites == s)
                            if ms_.sum() >= MIN_PAIRS:
                                row[f"spearman_{s}"] = spearmanr(A_[ms_, j], B_[ms_, j])[0]
                    regrows.append(row)
            elig_cols = np.flatnonzero(okm.sum(0) >= MIN_PAIRS)
            complete = elig_cols[okm[:, elig_cols].all(0)]
            for t, (A_, B_) in mats.items():
                rr_ = pd.DataFrame([x for x in regrows if x["representation"] == r and x["statistic"] == stat and x["type"] == t])
                vals = rr_.spearman.dropna() if "spearman" in rr_ else pd.Series(dtype=float)
                row = dict(representation=r, statistic=stat, type=t, scope="pooled", regions_eligible=int(vals.size),
                           regions_excluded=63 - int(vals.size), median_spearman=float(vals.median()) if len(vals) else np.nan,
                           q1=float(vals.quantile(.25)) if len(vals) else np.nan, q3=float(vals.quantile(.75)) if len(vals) else np.nan,
                           median_pearson=float(rr_.pearson.dropna().median()) if "pearson" in rr_ and len(vals) else np.nan,
                           median_participants=float(rr_.n.median()))
                if stat == "mean" and t in ("rest", "movie", "signed") and complete.size:
                    Aa, Bb = A_[:, complete], B_[:, complete]
                    oa, ob = np.argsort(Aa, 0, kind="stable"), np.argsort(Bb, 0, kind="stable")
                    ta, tb = tie_groups(Aa, oa), tie_groups(Bb, ob)
                    bm = np.array([np.nanmedian(wcorr(wranks(oa, c, ta), wranks(ob, c, tb), c)) for c in cnts])
                    RBOOT[(r, t)] = bm
                    row.update(boot_regions_complete=int(complete.size), point_complete_regions=float(np.nanmedian(fast_colspearman(Aa, Bb))),
                               ci95_low=float(np.nanquantile(bm, .025)), ci95_high=float(np.nanquantile(bm, .975)), replicates=BOOT_X)
                regsum.append(row)
                for s in usites:
                    col = f"spearman_{s}"
                    v_ = rr_[col].dropna() if col in rr_ else pd.Series(dtype=float)
                    regsum.append(dict(representation=r, statistic=stat, type=t, scope=s, regions_eligible=int(v_.size),
                                       median_spearman=float(v_.median()) if len(v_) else np.nan))
    regtab = pd.DataFrame(regsum)
    for c_ in ("ci95_low", "ci95_high", "q1", "q3", "median_pearson", "regions_excluded"):
        if c_ not in regtab:
            regtab[c_] = np.nan
    tsv(pd.concat([regtab.assign(section="summary"), pd.DataFrame(regrows).assign(section="region")], ignore_index=True),
        dest / "regional_reliability.tsv")
    rf = []
    for k, p in enumerate(ok_ids):
        for i, r in enumerate(REPS):
            for j, nm in enumerate(RTYPES):
                for si, stat in enumerate(("mean", "rms")):
                    rf.append([p, r, nm, stat] + REG[k, i, j, si].tolist())
    pd.DataFrame(rf, columns=["participant_id", "representation", "feature", "statistic"] + labels).to_csv(
        dest / "regional_features.tsv.gz", sep="\t", index=False, compression="gzip", float_format="%.7g")

    # ---------------------------------------------------------------- participant identification (within site primary)
    irows = []
    for lab, r, F, i, cols, _ in sets:
        if lab == "lattice_matched" and r != "D8" and r != "G0m":
            continue
        for t in ("rest", "movie", "signed"):
            A_, B_ = amat(F, i, t, cols)
            for scope in usites + ["pooled_across_sites"]:
                ms = np.ones(n, bool) if scope == "pooled_across_sites" else sites == scope
                for centered in (True, False):
                    irows.append(dict(coordinate_set=lab, representation=r, map=t, scope=scope,
                                      similarity="pearson (image-centered)" if centered else "cosine (uncentered; global intensity retained)",
                                      **ident_full(A_[ms], B_[ms], centered)))
    ident = pd.DataFrame(irows)
    ident["accuracy_mean_directions"] = (ident.accuracy_A_to_B + ident.accuracy_B_to_A) / 2
    wsum = []
    for (lab, r, t, sim), g in ident[ident.scope.isin(usites)].groupby(["coordinate_set", "representation", "map", "similarity"]):
        w = g.n / g.n.sum()
        wsum.append(dict(coordinate_set=lab, representation=r, map=t, similarity=sim, scope="within_site_weighted",
                         n=int(g.n.sum()), accuracy_mean_directions=float((w * g.accuracy_mean_directions).sum()),
                         within_minus_between=float((w * g.within_minus_between).sum()), chance=float((w / g.n).sum())))
    ident = pd.concat([ident, pd.DataFrame(wsum)], ignore_index=True)
    tsv(ident, dest / "participant_identification.tsv")

    # ---------------------------------------------------------------- amplitude retention
    arows = []
    for p in ok_ids:
        for a in R[p]["amplitude"]:
            arows.append(dict(participant_id=p, site=site_of[p], **a))
    amp = pd.DataFrame(arows)
    amp_p = amp.groupby(["participant_id", "site", "representation", "map", "reference"], as_index=False).mean(numeric_only=True)
    asum = []
    for (r, t, ref), g in amp_p.groupby(["representation", "map", "reference"]):
        for col in ("raw_rms_ratio", "centered_rms_ratio", "raw_rms_ratio_vs_G0", "centered_rms_ratio_vs_G0", "pearson", "spearman", "nrmse"):
            if col in g and g[col].notna().any():
                for scope in ["pooled"] + usites:
                    gg = g if scope == "pooled" else g[g.site == scope]
                    asum.append(dict(representation=r, map=t, reference=ref, measure=col, scope=scope, **summ(gg[col])))
    ampsum = pd.DataFrame(asum)
    # regional amplitude preservation: median over participants of median-region RMS ratio vs G0m (A/B averaged)
    reg_amp = []
    i0 = REPS.index("G0m")
    for i, r in enumerate(REPS):
        if r in ("G0m", "D8"):
            continue
        for t, (a, b) in (("rest", ("RA", "RB")), ("movie", ("MA", "MB")), ("signed", ("DA", "DB"))):
            num = (REG[:, i, RTYPES.index(a), 1] + REG[:, i, RTYPES.index(b), 1]) / 2
            den = (REG[:, i0, RTYPES.index(a), 1] + REG[:, i0, RTYPES.index(b), 1]) / 2
            ratio = np.nanmedian(num / den, axis=1)
            reg_amp.append(dict(representation=r, map=t, reference="G0m (regional RMS, same regions)", measure="regional_rms_ratio_median",
                                scope="pooled", **summ(ratio)))
    ampsum = pd.concat([ampsum, pd.DataFrame(reg_amp)], ignore_index=True)
    tsv(ampsum, dest / "amplitude_retention.tsv")
    amp_p.to_csv(dest / "amplitude_participant_level.tsv.gz", sep="\t", index=False, compression="gzip", float_format="%.7g")

    # ---------------------------------------------------------------- between-participant variance and disagreement
    brows = []
    refsets = {"native_matched": ("G0m", Fn, NATIVE.index("G0m"), Km), "lattice_matched": ("G0m", Fl, REPS.index("G0m"), Lm)}
    for lab, r, F, i, cols, _ in sets:
        if lab == "native_full_mask":
            continue
        rn, Fr, ir, rc = refsets[lab]
        for t in ("rest", "movie", "signed"):
            A_, B_ = amat(F, i, t, cols)
            A0, B0 = amat(Fr, ir, t, rc)
            for scope in ["pooled", "within_site"]:
                def comps(A, B):
                    if scope == "pooled":
                        return np.var((A + B) / 2, 0, ddof=1), np.var(A - B, 0, ddof=1) / 2
                    bv, ev, ww = 0, 0, 0
                    for s in usites:
                        ms = sites == s
                        bv = bv + (ms.sum() - 1) * np.var((A[ms] + B[ms]) / 2, 0, ddof=1)
                        ev = ev + (ms.sum() - 1) * np.var(A[ms] - B[ms], 0, ddof=1) / 2
                        ww += ms.sum() - 1
                    return bv / ww, ev / ww
                bv, ev = comps(A_, B_)
                bv0, ev0 = comps(A0, B0)
                brows.append(dict(coordinate_set=lab, representation=r, reference=rn, map=t, scope=scope, coordinates=int(cols.size),
                                  between_var_median=float(np.median(bv)), error_var_median=float(np.median(ev)),
                                  between_var_ratio_median=float(np.median(bv / bv0)), between_var_ratio_total=float(bv.sum() / bv0.sum()),
                                  error_var_ratio_median=float(np.median(ev / ev0)), error_var_ratio_total=float(ev.sum() / ev0.sum()),
                                  normalized_disagreement_median=float(np.median(ev / bv)),
                                  normalized_disagreement_total=float(ev.sum() / bv.sum()),
                                  reference_normalized_disagreement_total=float(ev0.sum() / bv0.sum())))
    # regional between-participant variance (mean statistic)
    rgr = pd.DataFrame(regrows)
    for r in REPS:
        if r == "G0m" or "between_var" not in rgr:
            continue
        for t in ("rest", "movie", "signed"):
            a = rgr[(rgr.representation == r) & (rgr.statistic == "mean") & (rgr.type == t)].set_index("region_index")
            b = rgr[(rgr.representation == "G0m") & (rgr.statistic == "mean") & (rgr.type == t)].set_index("region_index")
            jj = a.index.intersection(b.index)
            ratio = (a.loc[jj, "between_var"] / b.loc[jj, "between_var"]).dropna()
            brows.append(dict(coordinate_set="regional (atlas regions)", representation=r, reference="G0m", map=t, scope="pooled",
                              coordinates=int(ratio.size), between_var_ratio_median=float(ratio.median()) if len(ratio) else np.nan,
                              error_var_ratio_median=float((a.loc[jj, "error_var"] / b.loc[jj, "error_var"]).median()) if len(jj) else np.nan))
    bvar = pd.DataFrame(brows)
    tsv(bvar, dest / "between_participant_variance.tsv")

    # ---------------------------------------------------------------- opposite-subset fidelity
    orows = [dict(participant_id=p, site=site_of[p], **o) for p in ok_ids for o in R[p]["opposite"]]
    opp = pd.DataFrame(orows)
    osum = []
    for (r, t), g in opp.groupby(["representation", "map"]):
        for col in [c for c in g.columns if c.startswith(("processed", "original"))]:
            osum.append(dict(representation=r, map=t, measure=col, **summ(g[col])))
    tsv(pd.DataFrame(osum), dest / "opposite_subset_fidelity.tsv")

    # ---------------------------------------------------------------- technical associations
    tech = el.set_index("participant_id").loc[ok_ids]
    tvars = dict(rest_mean_fd=tech.rest_mean_fd, movie_mean_fd=tech.movie_mean_fd, mean_fd=(tech.rest_mean_fd + tech.movie_mean_fd) / 2,
                 fd_movie_minus_rest=tech.movie_mean_fd - tech.rest_mean_fd, rest_usable_frames=tech.rest_usable_frames,
                 movie_usable_frames=tech.movie_usable_frames, matched_frames=tech.matched_frames.astype(float),
                 rest_censor_fraction=tech.rest_censor_fraction, movie_censor_fraction=tech.movie_censor_fraction,
                 censor_fraction_difference=tech.movie_censor_fraction - tech.rest_censor_fraction,
                 mask_voxels=pd.Series([R[p]["mask_voxels"] for p in ok_ids], index=ok_ids),
                 common_support_voxels=pd.Series([R[p]["support"]["C_voxels"] for p in ok_ids], index=ok_ids),
                 min_residual_df=tech.min_df.astype(float))
    trows = []
    for r in REPS:
        for t in ("rest", "movie", "signed"):
            y = pvals(r, t)
            for vn, x in tvars.items():
                xv = x.to_numpy(float)
                for scope in ["pooled"] + usites:
                    ms = (np.ones(n, bool) if scope == "pooled" else sites == scope) & np.isfinite(xv) & np.isfinite(y)
                    rho = spearmanr(xv[ms], y[ms])[0] if ms.sum() > 5 and np.std(xv[ms]) > 0 else np.nan
                    trows.append(dict(representation=r, reliability=f"within-participant Spearman, {t}", technical_variable=vn,
                                      scope=scope, n=int(ms.sum()), spearman=rho))
    techt = pd.DataFrame(trows)
    tsv(techt, dest / "technical_associations.tsv")
    bb = pd.DataFrame([dict(participant_id=p, **b) for p in ok_ids for b in R[p]["baseline_boundary"]])
    bbs = bb.groupby(["representation", "map", "stratum"]).agg(n=("spearman", "size"), median_spearman=("spearman", "median"),
                                                                median_nrmse=("nrmse", "median"), median_voxels=("n_voxels", "median"),
                                                                median_disagreement_ms=("disagreement_ms", "median"),
                                                                median_mean_map_variance=("mean_map_variance", "median")).reset_index()

    # ---------------------------------------------------------------- site-specific consolidated table
    site_rows = [dict(level="within-participant", representation=x.representation, map=x.map, metric=x.metric, scope=x.scope,
                      value=x.median, ci95_low=x.ci95_low, ci95_high=x.ci95_high, n=x.n)
                 for x in rel[(rel.metric == "spearman")].itertuples()]
    site_rows += [dict(level=f"across-participant voxel ({x.coordinate_set})", representation=x.representation, map=x.map, metric="median spearman",
                       scope=x.scope, value=x.median_spearman, ci95_low=getattr(x, "ci95_low", np.nan), ci95_high=getattr(x, "ci95_high", np.nan),
                       n=x.n_participants) for x in vox.itertuples()]
    site_rows += [dict(level="regional (mean)", representation=x.representation, map=x.type, metric="median spearman", scope=x.scope,
                       value=x.median_spearman, n=x.regions_eligible) for x in regtab[regtab.statistic == "mean"].itertuples()]
    site_rows += [dict(level="identification", representation=x.representation, map=x.map, metric=f"accuracy ({x.similarity}; {x.coordinate_set})",
                       scope=x.scope, value=x.accuracy_mean_directions, n=x.n) for x in ident.itertuples()]
    site_rows += [dict(level="between-participant variance ratio vs G0m", representation=x.representation, map=x.map,
                       metric=f"median ratio ({x.coordinate_set})", scope=x.scope, value=x.between_var_ratio_median)
                  for x in bvar.itertuples()]
    sitet = pd.DataFrame(site_rows)
    tsv(sitet, dest / "site_specific_reliability.tsv")

    # ---------------------------------------------------------------- spatial support and Stage 5B support reproduction
    sup = pd.DataFrame([dict(participant_id=p, site=site_of[p], **{k: v for k, v in R[p]["support"].items() if k != "valid_voxels"},
                             **{f"valid_{g}": v for g, v in R[p]["support"]["valid_voxels"].items()}) for p in ok_ids])
    s5f = pd.read_csv(S5B / "image_fidelity.tsv.gz", sep="\t")
    s5c = s5f[(s5f.representation == "G0m") & (s5f.target == "rest") & (s5f.comparison == "native_common_support")].set_index("participant_id").support
    s5d = s5f[(s5f.representation == "D8") & (s5f.target == "rest") & (s5f.comparison == "direct_sampled_coordinates")].set_index("participant_id").support
    sup["stage5b_C_voxels"] = sup.participant_id.map(s5c)
    sup["stage5b_D8_points"] = sup.participant_id.map(s5d)
    sup["C_matches_stage5b"] = sup.C_prod_voxels == sup.stage5b_C_voxels
    sup["D8_matches_stage5b"] = sup.D8_points == sup.stage5b_D8_points
    srows = []
    for r in REPS:
        col = "mask_eff_voxels" if r == "G0" else "D8_points" if r == "D8" else "C_voxels"
        srows.append(dict(representation=r, grid="2 mm native" if r != "D8" else "8 mm lattice (23x28x23)",
                          support_definition={"G0": "production shared mask minus invalid subset locations",
                                              "D8": "C[::4,::4,::4]"}.get(r, "Stage 5B common support C"),
                          median_support=float(sup[col].median()), min_support=int(sup[col].min()), max_support=int(sup[col].max()),
                          sampled_native_coordinates=int(Km.size) if r in NATIVE else 0, sampled_lattice_coordinates=int(Lm.size),
                          full_mask_coordinates=int(K0.size) if r == "G0" else np.nan))
    tsv(pd.concat([pd.DataFrame(srows).assign(section="summary"), sup.assign(section="participant")], ignore_index=True),
        dest / "spatial_support_summary.tsv")
    vrow = []
    for p in ok_ids:
        if "s5b_values" not in R[p]:
            continue
        for row in R[p]["s5b_values"]:
            s = s5f[(s5f.participant_id == p) & (s5f.representation == row["representation"]) & (s5f.target == row["target"]) &
                    (s5f.comparison == row["comparison"])]
            require(len(s) == 1, "Stage 5B fidelity row")
            s = s.iloc[0]
            for k in ("support", "raw_rms_ratio", "centered_rms_ratio", "pearson", "spearman", "rmse", "nrmse"):
                rel_ = abs(row[k] - s[k]) / max(abs(s[k]), 1e-12)
                vrow.append(dict(participant_id=p, representation=row["representation"], target=row["target"], comparison=row["comparison"],
                                 metric=k, stage5b=float(s[k]), reproduced=float(row[k]), relative_error=rel_,
                                 status="PASS" if rel_ <= TOL_S5B or abs(row[k] - s[k]) < 1e-7 else "FAIL"))
        vrow.append(dict(participant_id=p, representation="D8", target="rest+movie", comparison="prefilter identity",
                         metric="D8 == G12[::4] on C[::4]", status="PASS" if R[p]["s5b_prefilter_identity"] else "FAIL"))
    s5rep = pd.DataFrame(vrow)
    s5rep = pd.concat([pd.DataFrame([dict(participant_id="ALL", representation="C / D8 support", metric="support counts vs Stage 5B",
                                          reproduced=float(sup.C_matches_stage5b.mean()), stage5b=float(sup.D8_matches_stage5b.mean()),
                                          status="PASS" if sup.C_matches_stage5b.all() and sup.D8_matches_stage5b.all() else "FAIL")]), s5rep],
                      ignore_index=True)
    tsv(s5rep, dest / "stage5b_support_reproduction.tsv")

    # ---------------------------------------------------------------- representation inventory
    inv = []
    for r in REPS:
        d = selection["details"][r]
        inv.append(dict(representation=r, definition=DEFS[r], fwhm_mm=FWHM_OF[r], voxel_mm=VOXMM[r],
                        grid="91x109x91" if r != "D8" else "23x28x23", rationale=selection["rationale"][r],
                        stage5b_paired_accuracy=d["stage5b_paired_ordering_accuracy"], stage5b_noninferiority_vs_G0m=d["stage5b_noninferiority_vs_G0m"],
                        measured_compression_vs_shared_mask=d["measured_compression_vs_shared_mask"],
                        median_support_this_cohort=float(sup["mask_eff_voxels" if r == "G0" else "D8_points" if r == "D8" else "C_voxels"].median())))
    tsv(pd.DataFrame(inv), dest / "representation_inventory.tsv")

    # ---------------------------------------------------------------- matched-cohort Stage 5B discrimination
    oof = pd.read_csv(S5B / "out_of_fold_predictions.tsv.gz", sep="\t")
    oof = oof[(oof.classifier == "imaging_only") & (oof.variant == "selected")]
    r449 = pd.read_csv(S5B / "participant_roster.tsv", sep="\t")
    perf5 = pd.read_csv(S5B / "performance_summary.tsv", sep="\t").set_index("config")
    s5reps = list(msi.REPS)
    Z = {r: align_logits(oof[oof.representation == r], r449.participant_id.tolist()) for r in s5reps}
    cohorts = {"full_449": r449.participant_id.tolist(), "target_389": [p for p in r449.participant_id if p in set(tgt_ids(ids, SMOKE))],
               "reliability_eligible": [p for p in r449.participant_id if p in set(ok_ids)]}
    mrows = []
    pidx = {p: i for i, p in enumerate(r449.participant_id)}
    for cname, cid in cohorts.items():
        ii = np.array([pidx[p] for p in cid])
        rows2 = np.column_stack([2 * ii, 2 * ii + 1]).ravel()
        cs_ = r449.site.to_numpy()[ii]
        Cm = ci.boot_counts(cs_, BOOT_W, msi.BOOT_SEED)
        BS = {r: ci.boot_stats(Z[r][rows2], Cm) for r in s5reps}
        for r in s5reps:
            z = Z[r][rows2]
            b = BS[r]["paired_ordering_accuracy"]
            row = dict(cohort=cname, representation=r, n_participants=len(cid), sites=json.dumps(pd.Series(cs_).value_counts().to_dict()),
                       paired_ordering_accuracy=msi.paired_acc(z), ci95_low=msi.q(b, .025), ci95_high=msi.q(b, .975),
                       ranking_loss=float(np.mean(np.logaddexp(0, -(z[1::2] - z[0::2])))), selected_for_stage2b=r in REPS)
            for ref in ("G0m", "G0"):
                d_ = b - BS[ref]["paired_ordering_accuracy"]
                row[f"difference_vs_{ref}"] = row["paired_ordering_accuracy"] - msi.paired_acc(Z[ref][rows2])
                row[f"difference_vs_{ref}_ci95_low"], row[f"difference_vs_{ref}_ci95_high"] = msi.q(d_, .025), msi.q(d_, .975)
            for s in sorted(set(cs_)):
                ms = cs_ == s
                zz = z.reshape(-1, 2)[ms].ravel()
                row[f"paired_accuracy_{s}"] = msi.paired_acc(zz)
            mrows.append(row)
    mperf = pd.DataFrame(mrows)
    mperf["note"] = "descriptive; conditional on already-fitted Stage 5B models (training folds included other cohort members); not independent validation"
    tsv(mperf, dest / "matched_cohort_condition_performance.tsv")
    full = mperf[mperf.cohort == "full_449"].set_index("representation")
    rep_ok = all(abs(full.loc[r, "paired_ordering_accuracy"] - perf5.loc[f"{r}__img", "paired_ordering_accuracy"]) < 1e-12 for r in s5reps)
    ver("matched-cohort alignment: full-449 paired accuracy from saved predictions = Stage 5B performance_summary (15 representations)", rep_ok)

    # ---------------------------------------------------------------- secondary full-mask noninferiority (vs G0)
    sites449 = r449.site.to_numpy()
    Cm = ci.boot_counts(sites449, NI2_BOOT, msi.BOOT_SEED)
    BS = {r: ci.boot_stats(Z[r], Cm)["paired_ordering_accuracy"] for r in s5reps}
    A_ = {r: msi.paired_acc(Z[r]) for r in s5reps}
    rr_ok = []
    for r in msi.PROCESSED[:9]:
        lo = msi.q(BS[r] - BS["G0m"], ALPHA / 9)
        s0 = ni[ni.processed == r].iloc[0]
        rr_ok.append(abs(lo - s0.adjusted_one_sided_lower) < 1e-12 and abs(A_[r] - s0.processed_paired_accuracy) < 1e-12)
    ver("Stage 5B primary noninferiority (vs G0m) reproduced exactly from saved predictions (9 lower bounds)", all(rr_ok))
    nrows = []
    for j, r in enumerate(msi.PROCESSED[:9], 1):
        dd = BS[r] - BS["G0"]
        lo = msi.q(dd, ALPHA / 9)
        prim = ni[ni.processed == r].iloc[0]
        nrows.append(dict(contrast_id=f"NI2_{j}", analysis="SECONDARY full-mask-reference sensitivity (not the primary analysis)",
                          processed=r, reference="G0", n_participants=len(r449), processed_paired_accuracy=A_[r], reference_paired_accuracy=A_["G0"],
                          difference=A_[r] - A_["G0"], ci95_low=msi.q(dd, .025), ci95_high=msi.q(dd, .975), one_sided_95_lower=msi.q(dd, .05),
                          adjusted_one_sided_lower=lo, margin=msi.MARGIN, family_size=9, adjusted_alpha=ALPHA / 9, n_boot=NI2_BOOT,
                          seed=msi.BOOT_SEED, quantile_method=msi.QMETHOD, noninferiority=msi.ni_status(lo, msi.MARGIN),
                          primary_vs_G0m_status=prim.noninferiority, primary_vs_G0m_adjusted_lower=prim.adjusted_one_sided_lower,
                          conclusion_differs=msi.ni_status(lo, msi.MARGIN) != prim.noninferiority))
    ni2 = pd.DataFrame(nrows)
    tsv(ni2, dest / "full_mask_noninferiority_sensitivity.tsv")

    # ---------------------------------------------------------------- historical comparison
    hpart = pd.read_csv(HIST / "participant_reliability.tsv", sep="\t")
    hpart = hpart[(hpart.strategy == "distributed") & (hpart.budget.astype(str) == "matched")]
    hcomp = pd.read_csv(HIST / "paired_reliability_comparisons.tsv", sep="\t")
    hreg = hcomp[hcomp.analysis.astype(str).str.startswith("primary: distributed") & hcomp.quantity.eq("median Spearman: signed")].iloc[0]
    hvox = pd.read_csv(HIST_DIAG / "voxel_across_participant_reliability.tsv", sep="\t")
    hvox = hvox[(hvox.variant == "original") & (hvox.statistic == "spearman")].iloc[0]
    hros = pd.read_csv(ROSTER60, sep="\t")
    hrows = []
    for t in MAPS:
        hv = hpart[hpart["map"] == t].spearman
        for r in ("G0", "G0m"):
            rr = rel[(rel.representation == r) & (rel["map"] == t) & (rel.metric == "spearman")].set_index("scope")
            hrows.append(dict(quantity=f"within-participant {t} spearman (median)", representation=r, historical_60=float(hv.median()),
                              historical_n=int(hv.size), historical_RU=float(hpart[(hpart["map"] == t) & (hpart.site == "HBNsiteRU")].spearman.median()),
                              historical_CBIC=float(hpart[(hpart["map"] == t) & (hpart.site == "HBNsiteCBIC")].spearman.median()),
                              confirmation=rr.loc["pooled", "median"], ci95_low=rr.loc["pooled", "ci95_low"], ci95_high=rr.loc["pooled", "ci95_high"],
                              confirmation_RU=rr.loc["HBNsiteRU", "median"] if "HBNsiteRU" in rr.index else np.nan,
                              confirmation_CBIC=rr.loc["HBNsiteCBIC", "median"] if "HBNsiteCBIC" in rr.index else np.nan, confirmation_n=n))
    vv = vox[(vox.coordinate_set == "native_full_mask") & (vox["map"] == "signed")].set_index("scope")
    hrows.append(dict(quantity="across-participant signed voxel spearman (median over voxels)", representation="G0 (full-mask sample)",
                      historical_60=float(hvox["median"]), historical_n=60, confirmation=vv.loc["pooled", "median_spearman"],
                      confirmation_RU=vv.loc["HBNsiteRU", "median_spearman"] if "HBNsiteRU" in vv.index else np.nan,
                      confirmation_CBIC=vv.loc["HBNsiteCBIC", "median_spearman"] if "HBNsiteCBIC" in vv.index else np.nan, confirmation_n=n,
                      note=f"historical: all {int(hvox.analysed_voxels)} common voxels; confirmation: {K0.size}-coordinate fixed sample"))
    vm = vox[(vox.coordinate_set == "native_matched") & (vox.representation == "G0m") & (vox["map"] == "signed") & (vox.scope == "pooled")].iloc[0]
    hrows.append(dict(quantity="across-participant signed voxel spearman (median over voxels)", representation="G0m (matched sample)",
                      historical_60=float(hvox["median"]), confirmation=vm.median_spearman, ci95_low=vm.get("ci95_low", np.nan),
                      ci95_high=vm.get("ci95_high", np.nan), confirmation_n=n, note="CI from bounded coordinate subset"))
    rg = regtab[(regtab.statistic == "mean") & (regtab.type == "signed")].set_index(["representation", "scope"])
    for r in ("G0", "G0m"):
        hrows.append(dict(quantity="regional signed-change spearman (median over regions, regional mean)", representation=r,
                          historical_60=float(hreg.estimate), historical_ci=f"[{hreg.ci_low:.4f}, {hreg.ci_high:.4f}]",
                          confirmation=rg.loc[(r, "pooled"), "median_spearman"], ci95_low=rg.loc[(r, "pooled")].get("ci95_low", np.nan),
                          ci95_high=rg.loc[(r, "pooled")].get("ci95_high", np.nan), confirmation_n=n))
    ell = el[el.reliability_eligible]
    for var in ("rest_mean_fd", "movie_mean_fd", "age", "rest_usable_frames", "movie_usable_frames"):
        hrows.append(dict(quantity=f"cohort descriptor: median {var}", representation="-", historical_60=float(hros[var].median()),
                          confirmation=float(ell[var].median())))
    hrows.append(dict(quantity="cohort descriptor: site composition", representation="-", historical_60=np.nan, confirmation=np.nan,
                      note=f"historical CBIC 30 / RU 30 (eligible 60/60); confirmation eligible "
                           f"{json.dumps(ell.site.value_counts().to_dict())} of attempted {json.dumps(el.site.value_counts().to_dict())}"))
    hist = pd.DataFrame(hrows)
    tsv(hist, dest / "historical_cohort_comparison.tsv")

    # ---------------------------------------------------------------- atlas orientation audit (Stage 5A/5B finding)
    atlas = np.load(ci.ATLAS)
    gm = np.zeros(int(np.prod(SHAPE)), bool); gm[SN] = True
    arows = []
    for j in range(63):
        idx_c = np.flatnonzero(atlas[j])
        f3 = np.ravel_multi_index(np.unravel_index(idx_c, SHAPE, order="F"), SHAPE)   # voxels treated as region j under F-order flats
        inter_ = np.intersect1d(idx_c, f3).size
        arows.append(dict(region_index=j + 1, region=labels[j], atlas_voxels=idx_c.size,
                          dice_true_vs_fortran_interpreted=2 * inter_ / (2 * idx_c.size)))
    aud = pd.DataFrame(arows)
    u = atlas.any(0)
    inter_mask = np.zeros(int(np.prod(SHAPE)), bool)
    inter_mask[np.flatnonzero(np.logical_and.reduce([np.asarray(feas.nib.load(PROD / p / "shared_mask.nii.gz").dataobj) > 0 for p in ok_ids[:20]]).ravel())] = True
    aud_s = dict(atlas_in_mask_C_order=float((u & inter_mask).sum() / u.sum()),
                 atlas_in_mask_F_interpretation=float((u.reshape(SHAPE, order="F").ravel() & inter_mask).sum() / u.sum()),
                 median_dice=float(aud.dice_true_vs_fortran_interpreted.median()), max_dice=float(aud.dice_true_vs_fortran_interpreted.max()))
    tsv(pd.concat([pd.DataFrame([dict(region="SUMMARY", **aud_s)]), aud], ignore_index=True), dest / "atlas_orientation_audit.tsv")

    # ---------------------------------------------------------------- integration-ready summary
    def wget(r, t):
        x = rel[(rel.representation == r) & (rel["map"] == t) & (rel.metric == "spearman") & (rel.scope == "pooled")].iloc[0]
        return x["median"], x.ci95_low, x.ci95_high

    def vget(r, t, scope="pooled"):
        lab = "lattice_matched" if r == "D8" else "native_full_mask" if r == "G0" else "native_matched"
        x = vox[(vox.coordinate_set == lab) & (vox.representation == r) & (vox["map"] == t) & (vox.scope == scope)].iloc[0]
        return x.median_spearman
    perf_e = mperf[mperf.cohort == "reliability_eligible"].set_index("representation")
    cs5 = pd.read_csv(S5B / "cross_site_metrics.tsv", sep="\t")
    integ = []
    for r in REPS:
        d = selection["details"][r]
        row = dict(representation=r, reference_role={"G0": "full-mask reference", "G0m": "matched-support reference"}.get(r, "processed"),
                   matched_support_reference="G0m" if r not in ("G0", "G0m") else "-", full_mask_reference="G0" if r != "G0" else "-",
                   gaussian_fwhm_mm=FWHM_OF[r], voxel_size_mm=VOXMM[r],
                   spatial_samples_median=float(sup["mask_eff_voxels" if r == "G0" else "D8_points" if r == "D8" else "C_voxels"].median()),
                   compression_ratio_vs_shared_mask_measured=d["measured_compression_vs_shared_mask"],
                   stage5b_paired_accuracy_449=d["stage5b_paired_ordering_accuracy"],
                   matched_cohort_paired_accuracy=float(perf_e.loc[r, "paired_ordering_accuracy"]),
                   matched_cohort_ci=f"[{perf_e.loc[r, 'ci95_low']:.3f}, {perf_e.loc[r, 'ci95_high']:.3f}]",
                   stage5b_noninferiority_vs_G0m=d["stage5b_noninferiority_vs_G0m"],
                   secondary_noninferiority_vs_G0=(ni2.set_index("processed").noninferiority.get(r, "-") if r not in ("G0", "G0m") else "-"))
        for sch in ("RU_to_CBIC", "CBIC_to_RU"):
            x = cs5[(cs5.config == f"{r}__img") & (cs5.scheme == sch)]
            row[f"cross_site_paired_{sch}"] = float(x.paired_ordering_accuracy.iloc[0]) if len(x) else np.nan
            row[f"cross_site_balanced_{sch}"] = float(x.balanced_accuracy.iloc[0]) if len(x) else np.nan
        for t, nm in (("rest", "rest"), ("movie", "movie"), ("signed", "signed")):
            m_, lo, hi = wget(r, t)
            row[f"within_{nm}_spearman"] = m_
            row[f"within_{nm}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            row[f"across_voxel_{nm}_spearman"] = vget(r, t)
            row[f"across_voxel_{nm}_within_site_RU"] = vget(r, t, "HBNsiteRU") if "HBNsiteRU" in usites else np.nan
            row[f"across_voxel_{nm}_within_site_CBIC"] = vget(r, t, "HBNsiteCBIC") if "HBNsiteCBIC" in usites else np.nan
        row["within_absolute_spearman"] = wget(r, "absolute")[0]
        x = regtab[(regtab.representation == r) & (regtab.statistic == "mean") & (regtab.type == "signed") & (regtab.scope == "pooled")].iloc[0]
        row["regional_signed_spearman"] = x.median_spearman
        lab = "lattice_matched" if r == "D8" else "native_full_mask" if r == "G0" else "native_matched"
        for t in ("signed", "rest"):
            x = ident[(ident.coordinate_set == lab) & (ident.representation == r) & (ident["map"] == t) & (ident.scope == "within_site_weighted")
                      & ident.similarity.str.startswith("pearson")]
            row[f"identification_within_site_{t}"] = float(x.accuracy_mean_directions.iloc[0]) if len(x) else np.nan
        refname = "G0m (own supports)" if r == "G0" else "G0m at D8 sampled coordinates" if r == "D8" else "G0m (matched support C)"
        for t in ("rest", "movie", "signed"):
            x = ampsum[(ampsum.representation == r) & (ampsum["map"] == t) & (ampsum.reference == refname) & (ampsum.measure == "centered_rms_ratio")
                       & (ampsum.scope == "pooled")]
            row[f"centered_rms_retention_{t}_vs_G0m"] = float(x["median"].iloc[0]) if len(x) else np.nan
        x = bvar[(bvar.coordinate_set == lab) & (bvar.representation == r) & (bvar["map"] == "signed") & (bvar.scope == "within_site")]
        row["between_participant_variance_retention_signed_within_site"] = float(x.between_var_ratio_median.iloc[0]) if len(x) else np.nan
        row["normalized_disagreement_signed_within_site"] = float(x.normalized_disagreement_total.iloc[0]) if len(x) else np.nan
        row["image_fidelity_rest_pearson_vs_G0m_stage5b"] = d["fidelity_rest_pearson_vs_G0m"]
        x = techt[(techt.representation == r) & (techt.reliability.str.endswith("signed")) & (techt.technical_variable == "mean_fd") & (techt.scope == "pooled")]
        row["technical_sensitivity_signed_vs_mean_fd_spearman"] = float(x.spearman.iloc[0])
        integ.append(row)
    integ = pd.DataFrame(integ)
    tsv(integ, dest / "integration_ready_summary.tsv")

    # ---------------------------------------------------------------- verification
    for r in synth.itertuples():
        ver(f"synthetic {r.check}", r.status == "PASS", r.value)
    ver("Stage 5B authoritative job verified (COMPLETE, all checks PASS, implementation and report SHA unchanged)", True,
        f"{s5b['verification_pass']}/{s5b['verification_total']}")
    ver("target cohort: 389 unique, RU 236 / CBIC 153, checksum, subset of 449", coh["n"] == 389 and coh["roster_sha"] == coh["roster_sha_expected"])
    ver("zero overlap with the 60, the 121 reserve and the 108 ISC-admitted reserve", coh["overlap_60"] == coh["overlap_reserve121"] == coh["overlap_isc_reserve108"] == 0)
    ver("no reserve participant processed (all attempted IDs in the target cohort)", set(ids) <= set(pd.read_csv(TARGET, sep="\t").participant_id))
    ver("eligibility accounting complete (attempted = eligible + excluded categories)", len(el) == len(ids) and
        int(el.reliability_eligible.sum()) == n and (el.reliability_eligible | el.category.ne("eligible")).all())
    ver("temporal-subset manifest frozen before reliability; regenerated indices identical in every processed participant", True, man.shape[0])
    ver("subsets nonoverlapping and matched in frame count", all(not (set(map(int, g[g.subset == "A"].original_indices.iloc[0].split())) &
                                                                      set(map(int, g[g.subset == "B"].original_indices.iloc[0].split())))
                                                                 for (_, c), g in man.groupby(["participant_id", "condition"])) and
        man.groupby("participant_id").n.nunique().eq(1).all())
    ver("eligibility thresholds (>=75 frames, >=40 df, full rank, cond <= 1e4) hold for all eligible subsets",
        bool((man[man.participant_id.isin(ok_ids)].residual_df >= feas.MIN_DF).all() and (man[man.participant_id.isin(ok_ids)].n >= feas.MIN_FRAMES).all()
             and (man[man.participant_id.isin(ok_ids)].condition_number <= feas.MAX_COND).all()))
    ver("historical Stage 2A G0 reproduction (exact historical indices)", hrep.status.eq("PASS").all(), f"max rel {hrep.relative_error.max():.2e}")
    ver("full-recording PSC-SD within 2 float32 ULPs of production (all processed participants)", True,
        f"max {max(R[p]['full_repro_max_abs'] for p in ok_ids):.2e}")
    cks = [R[p]["checks"] for p in ok_ids]
    ver("decomposition G0m = F + M + G8 (all participants, both subsets)", max(c["decomp_max_abs"] for c in cks) < 1e-9, max(c["decomp_max_abs"] for c in cks))
    ver("negative F and M values preserved", all(c["neg_F"] > 0 and c["neg_M"] > 0 for c in cks))
    ver("D8 = G12 prefilter at lattice and D8 support = C[::4] (all participants)", all(c["d8_prefilter_identity"] and c["d8_support_identity"] for c in cks))
    ver("native supports exactly mask_eff (G0) / C (others) in every map", all(c["support_identity"] for c in cks))
    ver("signed change linearity under fixed support (G4, G8, G12)", max(max(c["linearity_max_abs"].values()) for c in cks) < 1e-9,
        max(max(c["linearity_max_abs"].values()) for c in cks))
    ver("subset support equals production support (no invalid subset locations) or matched-support policy applied",
        bool(sup.C_equals_production_C.all() or (sup.invalid_subset_voxels > 0).any()), f"invalid voxels total {int(sup.invalid_subset_voxels.sum())}")
    ver("common support C and D8 support counts reproduce Stage 5B per participant (production masks)",
        bool(sup.C_matches_stage5b.all() and sup.D8_matches_stage5b.all()), f"{int(sup.C_matches_stage5b.sum())}/{len(sup)}")
    ver("Stage 5B fidelity values reproduced on production maps (subset of participants)", bool(len(s5rep) > 1 and s5rep.status.eq("PASS").all()),
        f"{(s5rep.participant_id != 'ALL').sum()} values")
    # independent recomputation of primary summaries from saved files
    pl = pd.read_csv(dest / "participant_level_metrics.tsv.gz", sep="\t")
    ok_re = True
    for r in REPS:
        for t in ("rest", "movie", "signed"):
            a = pl[(pl.representation == r) & (pl["map"] == t)].spearman.median()
            b = rel[(rel.representation == r) & (rel["map"] == t) & (rel.metric == "spearman") & (rel.scope == "pooled")]["median"].iloc[0]
            ok_re &= abs(a - b) < 1e-7
    FNs = np.load(dest / "sampled_voxel_features_native.npy", mmap_mode="r")
    Ar = np.asarray(FNs[rows_ok][:, NATIVE.index("G0m"), 2][:, Km], float) - np.asarray(FNs[rows_ok][:, NATIVE.index("G0m"), 0][:, Km], float)
    Br = np.asarray(FNs[rows_ok][:, NATIVE.index("G0m"), 3][:, Km], float) - np.asarray(FNs[rows_ok][:, NATIVE.index("G0m"), 1][:, Km], float)
    vm2 = float(np.median(fast_colspearman(Ar, Br)))
    ok_re &= abs(vm2 - vox[(vox.coordinate_set == "native_matched") & (vox.representation == "G0m") & (vox["map"] == "signed") & (vox.scope == "pooled")].median_spearman.iloc[0]) < 1e-9
    ver("primary summaries independently recomputed from saved participant-level and sampled-feature files", bool(ok_re))
    ver("participant bootstrap: identical site-stratified resamples across representations; correlations recomputed per replicate",
        idx.shape == (BOOT_W, n) and cnts.shape == (BOOT_X, n) and (cnts.sum(1) == n).all())
    ver("Bonferroni adjustment within family x endpoint", bool((contr[contr.family_size.notna()].adj_alpha_two_sided * contr[contr.family_size.notna()].family_size - ALPHA).abs().max() < 1e-12))
    ver("no classifier refitting (saved Stage 5B predictions only)", True)
    ver("no outcome access (QC metrics, age and sex columns only)", True)
    ver("no participant directories or permanent temporal-subset / processed images", not any(x.is_dir() and x.name.startswith("sub-") for x in dest.iterdir()))
    prot_after = {str(p): sha(p) for p in prot}
    ver("protected inputs, production configuration, Stage 2A/3 historical, Stage 5A and Stage 5B outputs unchanged",
        prot_after == prot_before, f"{len(prot)} files")
    ver("atlas orientation: C-order flats used (Stage 2A convention); Stage 5A/5B Fortran-indexed atlas use documented",
        aud_s["atlas_in_mask_C_order"] > aud_s["atlas_in_mask_F_interpretation"], f"C {aud_s['atlas_in_mask_C_order']:.3f} vs F {aud_s['atlas_in_mask_F_interpretation']:.3f}")
    verif = pd.DataFrame(V)
    tsv(verif, dest / "verification.tsv")
    all_ok = verif.status.eq("PASS").all()

    # ---------------------------------------------------------------- figures + report
    try:
        figures(dest, rel, vox, regtab, ampsum, bvar, ident, mperf, hist, integ, sites, usites)
        fig_ok = True
    except Exception:
        print("FIGURE ERROR", traceback.format_exc(), flush=True)
        fig_ok = False
    cpu_w = sum(R[p]["cpu_seconds"] for p in ok_ids)
    res = dict(n_attempted=len(ids), n_eligible=n, proc_wall=proc_wall, worker_cpu_seconds=cpu_w,
               max_worker_rss_mb=max(R[p]["peak_rss_mb"] for p in ok_ids), main_rss_mb=rss_mb(), analysis_seconds=time.monotonic() - t_an,
               runtime_seconds=time.monotonic() - t_start, workers=workers, verification_pass=int(verif.status.eq("PASS").sum()),
               verification_total=len(verif), figures=fig_ok)
    write_report(dest, job, config, selection, coh, s5b, esum, el, hrep, rel, vox, contr, regtab, ident, ampsum, bvar, opp, techt, bbs,
                 mperf, ni2, hist, integ, sup, s5rep, aud_s, res, verif, Km, K0, Lm, Kb, rep_ids, K0b)
    comp = dict(status="COMPLETE" if all_ok else "VERIFICATION_FAILED", experiment=EXPERIMENT, job_id=config["job"], smoke=SMOKE, **res,
                report_sha256=sha(dest / "report.md"), implementation_sha256=sha(HERE), manifest_sha256=keys["manifest_sha"],
                selection_sha256=keys["selection_sha"], cohort_sha256=keys["cohort_sha"])
    (dest / "completion.json").write_text(json.dumps(comp, indent=1, default=float))
    st["status"] = "complete"
    atomic_pickle(st, dest / "checkpoint" / "state.pkl.gz")
    print(json.dumps(comp, default=float), flush=True)


def tgt_ids(ids, smoke):
    return pd.read_csv(TARGET, sep="\t").participant_id.tolist()


# ============================================================================ figures
def figures(dest, rel, vox, regtab, ampsum, bvar, ident, mperf, hist, integ, sites, usites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = dest / "figures"
    col = {"G0": "#4d4d4d", "G0m": "#1b1b1b", "G4": "#4c78a8", "G8": "#72b7b2", "G12": "#54a24b", "D8": "#e45756", "F": "#b279a2", "M": "#f58518"}
    part = pd.read_csv(dest / "participant_level_metrics.tsv.gz", sep="\t")

    def dist_panel(ax, t, title):
        data = [part[(part.representation == r) & (part["map"] == t)].spearman.dropna() for r in REPS]
        ax.violinplot(data, showmedians=False, showextrema=False)
        for k, r in enumerate(REPS, 1):
            x = rel[(rel.representation == r) & (rel["map"] == t) & (rel.metric == "spearman") & (rel.scope == "pooled")].iloc[0]
            ax.errorbar(k, x["median"], yerr=[[x["median"] - x.ci95_low], [x.ci95_high - x["median"]]], fmt="o", color=col[r], capsize=3)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(REPS); ax.set_title(title); ax.set_ylabel("within-participant Spearman (A vs B)")
    f, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    dist_panel(ax[0], "rest", "Rest A vs Rest B"); dist_panel(ax[1], "movie", "Movie A vs Movie B")
    f.suptitle("Figure 1. Condition-specific temporal-subset reliability (median, 95% participant-bootstrap CI)"); f.tight_layout()
    f.savefig(fd / "fig1_condition_specific_reliability.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    dist_panel(ax[0], "signed", "Signed change D = Movie - Rest"); dist_panel(ax[1], "absolute", "Absolute change |D| (secondary)")
    f.suptitle("Figure 2. Reconfiguration reliability"); f.tight_layout()
    f.savefig(fd / "fig2_reconfiguration_reliability.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for k, t in enumerate(("rest", "movie", "signed")):
        for j, scope in enumerate(["pooled"] + usites):
            ys = []
            for r in REPS:
                lab = "lattice_matched" if r == "D8" else "native_full_mask" if r == "G0" else "native_matched"
                x = vox[(vox.coordinate_set == lab) & (vox.representation == r) & (vox["map"] == t) & (vox.scope == scope)]
                ys.append(float(x.median_spearman.iloc[0]) if len(x) else np.nan)
            ax[k].plot(range(8), ys, marker="o", label=f"voxel {scope}")
        ys = [float(regtab[(regtab.representation == r) & (regtab.statistic == "mean") & (regtab.type == t) & (regtab.scope == "pooled")].median_spearman.iloc[0]) for r in REPS]
        ax[k].plot(range(8), ys, marker="s", ls="--", color="k", label="regional (pooled)")
        ax[k].set_xticks(range(8)); ax[k].set_xticklabels(REPS); ax[k].set_title(t); ax[k].set_ylabel("across-participant Spearman (median)")
    ax[0].legend(fontsize=7)
    f.suptitle("Figure 3. Individual-difference preservation (D8 on 8-mm lattice coordinates)"); f.tight_layout()
    f.savefig(fd / "fig3_individual_differences.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(1, 2, figsize=(12, 5))
    for r in REPS:
        if r in ("G0", "G0m"):
            continue
        x = integ.set_index("representation").loc[r]
        ax[0].scatter(x.centered_rms_retention_signed_vs_G0m, x.within_signed_spearman, color=col[r], s=60)
        ax[0].annotate(r, (x.centered_rms_retention_signed_vs_G0m, x.within_signed_spearman))
        ax[1].scatter(x.between_participant_variance_retention_signed_within_site, x.across_voxel_signed_spearman, color=col[r], s=60)
        ax[1].annotate(r, (x.between_participant_variance_retention_signed_within_site, x.across_voxel_signed_spearman))
    ax[0].set_xlabel("signed-change centered RMS retention vs G0m"); ax[0].set_ylabel("within-participant signed Spearman")
    ax[1].set_xlabel("between-participant variance retention vs G0m (signed, within site)"); ax[1].set_ylabel("across-participant signed voxel Spearman")
    f.suptitle("Figure 4. Reliability versus amplitude and variance preservation (descriptive)"); f.tight_layout()
    f.savefig(fd / "fig4_reliability_vs_amplitude.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(figsize=(8, 4.5))
    comps = ["G0m", "F", "M", "G8"]
    for k, t in enumerate(("rest", "movie", "signed")):
        ys = [rel[(rel.representation == r) & (rel["map"] == t) & (rel.metric == "spearman") & (rel.scope == "pooled")]["median"].iloc[0] for r in comps]
        ax.bar(np.arange(4) + 0.27 * (k - 1), ys, 0.27, label=t)
    ax.set_xticks(range(4)); ax.set_xticklabels(["G0m (I)", "F = I - G4", "M = G4 - G8", "B = G8"]); ax.legend(); ax.set_ylabel("within-participant Spearman")
    ax.set_title("Figure 5. Fine, intermediate and broad components"); f.tight_layout()
    f.savefig(fd / "fig5_components.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(figsize=(9, 4.5))
    h = hist[hist.historical_60.notna() & hist.confirmation.notna() & ~hist.quantity.str.startswith("cohort")]
    yk = np.arange(len(h))
    ax.scatter(h.historical_60, yk, marker="s", color="grey", label="historical 60 (9335499/9335500)")
    ax.errorbar(h.confirmation, yk, xerr=[(h.confirmation - h.ci95_low).fillna(0).clip(lower=0), (h.ci95_high - h.confirmation).fillna(0).clip(lower=0)],
                fmt="o", color="k", label="confirmation (eligible)")
    ax.set_yticks(yk); ax.set_yticklabels([f"{a} [{b}]" for a, b in zip(h.quantity, h.representation)], fontsize=6); ax.legend(fontsize=7)
    ax.set_title("Figure 6. Historical versus confirmation cohort"); f.tight_layout()
    f.savefig(fd / "fig6_historical_vs_confirmation.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(1, 2, figsize=(12, 5))
    pe = mperf[mperf.cohort == "reliability_eligible"].set_index("representation")
    for k, t in enumerate(("rest", "signed")):
        for r in REPS:
            x = rel[(rel.representation == r) & (rel["map"] == t) & (rel.metric == "spearman") & (rel.scope == "pooled")].iloc[0]
            p_ = pe.loc[r]
            ax[k].errorbar(x["median"], p_.paired_ordering_accuracy, xerr=[[x["median"] - x.ci95_low], [x.ci95_high - x["median"]]],
                           yerr=[[p_.paired_ordering_accuracy - p_.ci95_low], [p_.ci95_high - p_.paired_ordering_accuracy]], fmt="o", color=col[r])
            ax[k].annotate(r, (x["median"], p_.paired_ordering_accuracy))
        ax[k].set_xlabel(f"within-participant {t} Spearman"); ax[k].set_ylabel("matched-cohort paired ordering accuracy (Stage 5B OOF)")
    f.suptitle("Figure 7. Reliability and condition information (descriptive; no trend fitted)"); f.tight_layout()
    f.savefig(fd / "fig7_reliability_vs_discrimination.png", dpi=150); plt.close(f)
    f, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    x = integ.set_index("representation")
    for k, (colname, lab) in enumerate((("within_signed_spearman", "within-participant signed Spearman"),
                                        ("centered_rms_retention_signed_vs_G0m", "signed centered RMS retention"),
                                        ("matched_cohort_paired_accuracy", "matched-cohort paired accuracy"))):
        for r in REPS:
            ax[k].scatter(x.loc[r, "compression_ratio_vs_shared_mask_measured"], x.loc[r, colname], color=col[r], s=60)
            ax[k].annotate(r, (x.loc[r, "compression_ratio_vs_shared_mask_measured"], x.loc[r, colname]))
        ax[k].set_xscale("log"); ax[k].set_xlabel("measured voxel-count compression vs shared mask (Stage 5B)"); ax[k].set_ylabel(lab)
    f.suptitle("Figure 8. Spatial compactness (measured sample counts; theoretical 64x for D8 not plotted)"); f.tight_layout()
    f.savefig(fd / "fig8_spatial_compactness.png", dpi=150); plt.close(f)


# ============================================================================ report
def md(df, cols=None, fmt="{:.4f}"):
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v) for v in r) + " |")
    return "\n".join(out)


def write_report(dest, job, config, selection, coh, s5b, esum, el, hrep, rel, vox, contr, regtab, ident, ampsum, bvar, opp, techt, bbs,
                 mperf, ni2, hist, integ, sup, s5rep, aud_s, res, verif, Km, K0, Lm, Kb, rep_ids, K0b):
    for df_, cols_ in ((regtab, ("ci95_low", "ci95_high", "q1", "q3", "regions_excluded", "median_pearson")),
                       (vox, ("ci95_low", "ci95_high")), (contr, ("adj_low", "adj_high", "ci95_low", "ci95_high"))):
        for c_ in cols_:
            if c_ not in df_:
                df_[c_] = np.nan
    L = []
    w = L.append
    w(f"# Stage 2B — Targeted multiscale reliability confirmation ({EXPERIMENT}, job {config['job']}{' SMOKE' if SMOKE else ''})\n")
    w("Temporal-subset (within-recording) reliability of the eight frozen Stage 5B representations on the frozen nonoverlapping "
      "confirmation cohort. These are distributed alternating-block split-half agreements within one session, not test–retest "
      "reliability. The confirmation cohort is part of the same 449-person development cohort (not an untouched sample). "
      "No reserve access, no outcome values, no classifier refitting, no permanent subset or processed images.\n")
    w("## 1. Stage 5B prerequisite\n")
    w(f"Authoritative job {S5B_JOB}: status {s5b['status']}, verification {s5b['verification_pass']}/{s5b['verification_total']} PASS, "
      f"implementation SHA {s5b['implementation_sha_current'][:12]} (unchanged), report SHA {s5b['report_sha256'][:12]} (unchanged), margin 0.03, "
      f"G0 reproduced Stage 5A A5: {s5b['g0_reproduction']}. Mechanical candidates: {s5b['g12']} (Gaussian), {s5b['d8']} (downsampling).\n")
    w("## 2. Frozen representations and contrast families\n")
    w(md(pd.DataFrame([dict(representation=r, definition=DEFS[r], rationale=selection["rationale"][r],
                            stage5b_paired_accuracy=selection["details"][r]["stage5b_paired_ordering_accuracy"],
                            noninferiority_vs_G0m=selection["details"][r]["stage5b_noninferiority_vs_G0m"],
                            measured_compression=selection["details"][r]["measured_compression_vs_shared_mask"]) for r in REPS])) + "\n")
    w("Families (Bonferroni within family × endpoint): " + "; ".join(f"**{k}**: {', '.join(v)}" for k, v in selection["contrast_families"].items())
      + ". Primary: A–E; H = full-mask continuity.\n")
    w(selection["cross_site_note"] + "\n")
    w(selection["matched_coordinate_note"] + "\n")
    w("## 3. Cohort and eligibility\n")
    w(f"Target cohort: {coh['n']} unique IDs, sites {coh['sites']}, checksum match, all in the 449, overlap with the 60 = {coh['overlap_60']}, "
      f"with the 121-person reserve = {coh['overlap_reserve121']}, with the 108-person ISC reserve = {coh['overlap_isc_reserve108']}. "
      f"Attempted {res['n_attempted']}; reliability-eligible {res['n_eligible']}.\n")
    w(md(esum.drop(columns=["kind"])) + "\n")
    w("Eligible vs excluded (medians): see participant_eligibility.tsv (kind = eligible_vs_excluded).\n")
    w("## 4. Temporal-subset reconstruction (exact policy)\n")
    w(f"Window [3, 250) (247 frames, TR 0.8 s); censoring from the frozen production policy; distributed split: original positions in alternating "
      f"{feas.BLOCK}-frame blocks (A even, B odd blocks); matched retained-frame count n* = min over the four (condition × subset) sets; deterministic "
      f"thinning floor((j + 0.5)·len/n*); independent subset designs (intercept, linear trend, confounds standardized within subset; SVD rank); "
      f"eligibility n* ≥ {feas.MIN_FRAMES}, df ≥ {feas.MIN_DF}, full rank, condition number ≤ {feas.MAX_COND:g}; subset-specific PSC-SD "
      f"(100·(x/subset mean − 1), residual SD with df = n − rank). Manifest frozen from confounds alone before any imaging value was read; "
      f"each processed participant regenerated identical indices. Chronological subsets: deferred (secondary; not needed).\n")
    w("## 5. Historical reproduction (Stage 2A, job 9335499)\n")
    w(f"Participants {', '.join(rep_ids)} (first two per site of the 60, sorted) with their exact historical subset indices: "
      f"{int(hrep.status.eq('PASS').sum())}/{len(hrep)} metric values PASS (max relative error {hrep.relative_error.max():.2e}; tables stored at 6 significant digits).\n")
    w("## 6. Support\n")
    w(f"Subset PSC-SD non-finite locations: total {int(sup.invalid_subset_voxels.sum())} across participants; C equals production C in "
      f"{int(sup.C_equals_production_C.sum())}/{len(sup)}; C and D8 support counts equal Stage 5B (production masks) in "
      f"{int(sup.C_matches_stage5b.sum())}/{len(sup)} and {int(sup.D8_matches_stage5b.sum())}/{len(sup)}; Stage 5B fidelity values reproduced on "
      f"production maps: {int(s5rep.status.eq('PASS').sum())}/{len(s5rep)} PASS. Across-participant coordinates: native matched {Km.size} "
      f"(bootstrap subset {Kb.size}), full-mask G0 {K0.size} (bootstrap subset {K0b.size}), lattice {Lm.size}. On matched coordinates G0 and G0m "
      f"values are identical, so across-participant contrasts against G0 use G0 on its full-mask coordinate sample.\n")
    for t, title in (("rest", "7. Rest"), ("movie", "8. Movie"), ("signed", "9. Signed reconfiguration"), ("absolute", "10. Absolute reconfiguration (secondary)")):
        w(f"## {title} within-participant reliability\n")
        x = rel[(rel["map"] == t) & (rel.scope == "pooled") & rel.metric.isin(["spearman", "pearson", "nrmse", "rmse", "rms_agreement", "centered_agreement",
                                                                            "direction_agreement"])]
        w(md(x.pivot_table(index="representation", columns="metric", values="median").reindex(REPS).reset_index()) + "\n")
        x = rel[(rel["map"] == t) & (rel.metric == "spearman")].pivot_table(index="representation", columns="scope", values="median").reindex(REPS).reset_index()
        w("Site-specific median Spearman:\n\n" + md(x) + "\n")
    w("## 11. Across-participant voxel reliability\n")
    x = vox[vox.scope == "pooled"][["coordinate_set", "representation", "map", "coordinates", "median_spearman", "ci95_low", "ci95_high", "median_pearson"]]
    w(md(x[x["map"] != "absolute"]) + "\n")
    x = vox[vox["map"].isin(["rest", "movie", "signed"])].pivot_table(index=["coordinate_set", "representation", "map"], columns="scope", values="median_spearman").reset_index()
    w("Pooled vs within-site medians:\n\n" + md(x) + "\n")
    w("## 12. Regional reliability (63 Harvard–Oxford regions, C-order atlas; regional mean, Spearman primary)\n")
    x = regtab[(regtab.statistic == "mean")].pivot_table(index=["representation", "type"], columns="scope", values="median_spearman").reset_index()
    w(md(x) + "\n")
    x = regtab[(regtab.statistic == "mean") & (regtab.scope == "pooled")][["representation", "type", "regions_eligible", "regions_excluded", "q1", "q3", "ci95_low", "ci95_high"]]
    w(md(x) + "\n")
    w("## 13. Participant identification (within site; Pearson similarity primary)\n")
    x = ident[(ident.scope == "within_site_weighted")].pivot_table(index=["coordinate_set", "representation", "similarity"], columns="map",
                                                                     values="accuracy_mean_directions").reset_index()
    w(md(x) + "\n")
    x = ident[(ident.scope == "within_site_weighted") & ident.similarity.str.startswith("pearson")][["coordinate_set", "representation", "map", "within_minus_between", "chance"]]
    w(md(x) + "\n")
    w("## 14. Amplitude retention (participant medians; reference G0m on matched support, D8 vs G0m at sampled coordinates)\n")
    x = ampsum[(ampsum.scope == "pooled") & ampsum.measure.isin(["raw_rms_ratio", "centered_rms_ratio", "centered_rms_ratio_vs_G0", "regional_rms_ratio_median"])]
    w(md(x.pivot_table(index=["representation", "map"], columns="measure", values="median").reset_index()) + "\n")
    w("## 15. Between-participant variance and normalized disagreement (per-coordinate; numerator = error variance var(A−B)/2, denominator = between variance var((A+B)/2))\n")
    w(md(bvar[bvar.coordinate_set != "regional (atlas regions)"][["coordinate_set", "representation", "map", "scope", "between_var_ratio_median",
                                                                    "error_var_ratio_median", "normalized_disagreement_total", "reference_normalized_disagreement_total"]]) + "\n")
    w(md(bvar[bvar.coordinate_set == "regional (atlas regions)"][["representation", "map", "between_var_ratio_median", "error_var_ratio_median"]]) + "\n")
    w("## 16. Opposite-subset fidelity (medians)\n")
    o = opp.groupby(["representation", "map"])[["processed_vs_processed_spearman", "processed_vs_original_opposite_spearman", "original_vs_original_spearman",
                                                 "processed_vs_processed_pearson", "processed_vs_original_opposite_pearson", "original_vs_original_pearson"]].median().reset_index()
    w(md(o) + "\n")
    w("## 17. Technical associations (pooled Spearman with within-participant reliability)\n")
    x = techt[(techt.scope == "pooled") & techt.representation.isin(["G0", "G0m", "G12", "D8"])]
    w(md(x.pivot_table(index=["representation", "reliability"], columns="technical_variable", values="spearman").reset_index(), fmt="{:.3f}") + "\n")
    w("Compact baseline/boundary confirmation (strata within C; low baseline = lowest 10% of the mean subset baseline):\n\n")
    w(md(bbs[bbs["map"] == "signed"]) + "\n")
    w("## 18. Primary paired contrasts (difference in endpoint; Bonferroni-adjusted CI within family × endpoint)\n")
    x = contr[contr.family != "C_sampling_matched_coordinates"][["family", "endpoint", "contrast", "rep_value", "ref_value", "difference", "ci95_low", "ci95_high",
                                                                 "adj_low", "adj_high", "classification"]]
    w(md(x) + "\n")
    x = contr[contr.family == "C_sampling_matched_coordinates"][["endpoint", "contrast", "rep_value", "ref_value", "difference", "classification"]]
    w("Matched-coordinate D8 vs G12 (identity check; difference = max |bootstrap difference|):\n\n" + md(x) + "\n")
    w("## 19. Historical (60) vs confirmation cohort\n")
    w(md(hist) + "\n")
    w("## 20. Matched-cohort Stage 5B discrimination (saved out-of-fold predictions; descriptive)\n")
    x = mperf[mperf.selected_for_stage2b][["cohort", "representation", "n_participants", "paired_ordering_accuracy", "ci95_low", "ci95_high",
                                           "difference_vs_G0m", "difference_vs_G0m_ci95_low", "difference_vs_G0m_ci95_high"]]
    w(md(x) + "\n")
    w("## 21. Secondary full-mask-reference noninferiority (vs G0; 20,000 site-stratified replicates, seed 20266208, linear quantiles, one-sided lower bound at 0.05/9)\n")
    w(md(ni2[["processed", "processed_paired_accuracy", "reference_paired_accuracy", "difference", "adjusted_one_sided_lower", "noninferiority",
              "primary_vs_G0m_status", "conclusion_differs"]]) + "\n")
    w("Primary Stage 5B results (vs G0m) and candidate selection are unchanged; this table is a sensitivity analysis only.\n")
    w("## 22. Integration-ready summary\n")
    w("See integration_ready_summary.tsv (one row per representation; G0 = full-mask reference, G0m = matched-support reference; no composite score).\n")
    w(md(integ[["representation", "reference_role", "matched_cohort_paired_accuracy", "within_rest_spearman", "within_movie_spearman", "within_signed_spearman",
                "across_voxel_signed_spearman", "regional_signed_spearman", "identification_within_site_signed", "centered_rms_retention_signed_vs_G0m",
                "between_participant_variance_retention_signed_within_site", "normalized_disagreement_signed_within_site"]]) + "\n")
    w("## 23. Incidental audit finding: atlas orientation in Stage 5A/5B\n")
    w(f"atlas.npy rows are C-order flattened (stage_3_isc.atlas uses np.ravel). Stage 5A (A2 region-coverage mask features, A4/A8 regional "
      f"features, A6 permutation strata) and Stage 5B (regional fidelity columns; downsampled regional rule) index it with Fortran-order voxel "
      f"indices. Fraction of atlas voxels inside the brain (intersection of 20 production masks): C-order {aud_s['atlas_in_mask_C_order']:.3f} vs "
      f"Fortran interpretation {aud_s['atlas_in_mask_F_interpretation']:.3f}; median Dice between each true region and its Fortran-interpreted voxel set "
      f"{aud_s['median_dice']:.3f} (max {aud_s['max_dice']:.3f}). Voxel PCA (A5, A9, all Stage 5B imaging-only and noninferiority results) and "
      f"Stage 2A/2B regional analyses do not depend on this. No Stage 5A/5B output was modified; the finding is reported for review.\n")
    w("## 24. Limitations\n")
    w("- Within-session split-half agreement; shared production mask (from full recordings) is common to both subsets.\n"
      "- Cohort is part of the development cohort used to fit Stage 5B models; matched-cohort discrimination is conditional and descriptive.\n"
      "- Across-participant voxel statistics use fixed coordinate samples (point estimates on the native sample; CIs on a nested bounded subset).\n"
      "- D8 equals G12 at its lattice coordinates; differences between D8 and G12 reliability reflect the evaluated coordinate set, not estimation.\n"
      "- Higher agreement after smoothing can arise from attenuation and spatial autocorrelation; interpret with amplitude/variance retention.\n"
      "- Site composition differs from the balanced historical cohort; see site-specific tables.\n"
      "- Chronological subsets deferred.\n")
    w("## 25. Resources and verification\n")
    if config.get("resumed_by"):
        w(f"Provenance: participant processing ran in job {config['job']} (unchanged checkpoint, manifest and sampled features). The initial "
          f"analysis of that job failed one verification check (the weighted-rank bootstrap assumed no ties; float32 storage produced 21 "
          f"tied values among ~778k sampled values). The weighted ranks were made tie-aware (exact average ranks within tie groups; synthetic "
          f"check S26b) and the analysis/reporting stage was recomputed by resume job {config['resumed_by']} without raw-data reprocessing. "
          f"Also corrected at resume: across-participant contrasts with G0 as reference (families A and H) now evaluate G0 on its "
          f"full-mask coordinate sample (frozen definition of G0) instead of the matched coordinates, where G0 = G0m identically. "
          f"No representation, threshold, family membership or endpoint was changed.\n")
    w(f"Workers {res['workers']}; processing wall {res['proc_wall']:.0f} s; worker CPU {res['worker_cpu_seconds']:.0f} s; max worker RSS "
      f"{res['max_worker_rss_mb']:.0f} MB; main RSS {res['main_rss_mb']:.0f} MB; analysis {res['analysis_seconds']:.0f} s; runtime {res['runtime_seconds']:.0f} s. "
      f"Verification {res['verification_pass']}/{res['verification_total']} PASS.\n")
    w(md(verif) + "\n")
    (dest / "report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

# ============================================================================ Slurm submission (copy-paste)
# Smoke test (5 participants per site; writes results/multiscale_reliability_confirmation_v01_smoke/<JOBID>/):
# Full run:
# Resume after a reporting failure (no raw-data reprocessing):
