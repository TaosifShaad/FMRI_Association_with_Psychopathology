#!/usr/bin/env python3
"""reconfiguration_diagnostics_v01 — fine-grained PSC-SD reconfiguration reliability diagnostics (same 60 participants).

Targeted diagnostics of job 9128063 (Category C preserved). Reuses the verified feasibility implementation
(reconfiguration_feasibility.py: Stage 2 loader, subset design, PSC-SD estimator, smoothing, interior mask, metrics)
and the saved roster and temporal-subset indices. Everything voxel-wise stays in memory; only compact tables,
figures and a compact checkpoint are written. No outcomes, no reserve, no new images, no estimator, no prediction.

Exact PSC identity used for the normalization diagnostics (Stage 2 design always contains an intercept):
    PSC-SD = 100 * S / |m|,   S = SD of the nuisance-projected raw-intensity residual (numerator),
    m = baseline = mean raw intensity over the frames used for that estimate (retained frames, before regression).
"""
import gzip
import hashlib
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import kurtosis, rankdata, skew

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROJECT = HERE.parents[1]                                   # [relocation: path] analysis/multiscale_information_preservation
sys.path.insert(0, str(PROJECT / "stage_2_reliability/scripts"))   # [relocation: dependency] feasibility module now lives in Stage 2
import reconfiguration_feasibility as F  # noqa: E402  (module import only; its main() is not executed)

S2, ROOT, require, corr = F.S2, F.ROOT, F.require, F.corr
EXPERIMENT = "reconfiguration_diagnostics_v01"
RESULTS = HERE.parent / "results" / EXPERIMENT
# [relocation: path] Stage 2 result directory of the regenerated feasibility run (set by the wrapper); frozen inputs from config/
PREV = Path(os.environ.get("STAGE2_RESULT", str(PROJECT / "stage_2_reliability/results/reconfiguration_feasibility_v01/UNSET")))
INPUTS = PROJECT / "config"
ROSTER_SHA = "c22660cd275214de79bd8de4e575d148725ce83a8222f827f51d5c01c4e50475"
SEED, BOOT = F.SEED, F.BOOT
STRATS = ("distributed", "chronological")
EXTREME = {"E1": .001, "E2": .005, "E3": .01, "E4": .05}
WINSOR = {"E5": (.005, .995), "E6": (.01, .99)}
TOPS = (.001, .005, .01, .05)
FLOORS = (.05, .10, .20)
DENOM_FRACS = (.025, .05, .10, .20)
SCALES = (0., 2., 4., 6., 8.)
TOL_REF = 1e-5          # previous tables were written with %.6g
ALPHA = .05
N_CONTRASTS = 6
VOX_BOOT = 200          # bootstrap replicates for the whole-brain median across-participant voxel reliability (original map)
EXPECTED = {  # spec values (rounded); exact values are recovered from the saved tables
    "distributed rest voxel pearson": .9837, "distributed movie voxel pearson": .9826,
    "distributed signed voxel pearson": .9195, "distributed signed voxel spearman": .6485,
    "distributed absolute voxel spearman": .5043, "distributed signed regional spearman": .9065,
    "chronological signed voxel pearson": .1922, "chronological signed voxel spearman": .5448,
    "chronological signed regional spearman": .7254, "boundary/interior squared change disagreement": 15.64,
}
CONTRASTS = {
    "C1": "Change in the signed voxel Pearson-minus-Spearman gap (distributed): participant median of "
          "[(Pearson-Spearman) under E3 (directional exclusion of the 1% most extreme |change| voxels, averaged over both "
          "defining subsets)] minus [(Pearson-Spearman) under E0]. Negative = gap reduced.",
    "C2": "Change in chronological signed voxel Pearson: participant median of [Pearson under N1 shared full-recording "
          "denominator] minus [Pearson under N0 original subset-specific PSC].",
    "C3": "Boundary/interior normalized disagreement ratio (distributed, N0): participant median of ND_shell / ND_interior, "
          "ND = mean((D_A-D_B)^2) / (mean(D_A^2)+mean(D_B^2)) within the stratum (scale-free; shell = production mask minus "
          "6-neighbour interior; interior = all other mask voxels).",
    "C4": "Change in median-across-regions across-participant Spearman of regional mean signed change (distributed): "
          "L1 (minus each participant's subset-specific whole-brain mean change) minus L0, on common eligible regions; "
          "regional correlations recomputed inside each bootstrap replicate.",
    "C5": "Participant median of [within-participant voxel Spearman(A,B) of the fine component D-L4] minus "
          "[same for the broad component L4] (distributed, common smoothing support).",
    "C6": "Participant median within-participant voxel Spearman(A,B) of the component removed by 4 mm smoothing (D-L4); "
          "secondary: its difference from the original-map Spearman on the same support.",
}
BOOT_RULE = ("5,000 site-stratified participant bootstrap replicates (participants keep all maps together); statistic "
             "recomputed per replicate (median over resampled participants; C4 recomputes regional correlations); nominal "
             "2.5/97.5 percentiles and Bonferroni 0.05/6 two-sided percentiles.")
DECISION_RULES = {
    "tail": "C1 reduces the median Pearson-Spearman gap by >= 50% (relative to the E0 gap)",
    "normalization": "C2 >= 0.15",
    "boundary": "C3 > 2",
    "global": "C4 <= -0.15",
    "fine_unstable": "median fine-scale (D-L4) voxel Spearman after E3 exclusion < 0.60",
    "removed_reproducible": "C6 lower nominal CI > 0.30 and 4 mm amplitude retention < 0.80",
    "temporal": "chronological signed voxel Spearman under N1 + E3 is >= 0.10 below distributed (participant medians)",
    "classification": "A if tail or normalization; B if fine_unstable and removed_reproducible and not A; "
                      "C if global, or neither fine_unstable nor removed_reproducible; D if temporal. "
                      "Exactly one -> that category; several -> E (mixed, all listed); none -> E (inconclusive).",
}


# ============================================================================ helpers
def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rank_corr(a, b):
    return corr(rankdata(a), rankdata(b)) if a.std() > 0 and b.std() > 0 else np.nan


def pair_metrics(a, b, ref_scale=None, rms_ref=None):
    d = a - b
    avg = (a + b) / 2
    rmse = float(np.sqrt(np.mean(d * d)))
    out = dict(n=int(len(a)), pearson=corr(a, b), spearman=rank_corr(a, b), rmse=rmse, mae=float(np.mean(np.abs(d))),
               nrmse_retained=rmse / avg.std() if avg.std() > 0 else np.nan,
               direction_agreement=float(np.mean(np.sign(a) == np.sign(b))),
               rms_amplitude=float(np.sqrt((np.mean(a * a) + np.mean(b * b)) / 2)),
               covariance=float(np.mean((a - a.mean()) * (b - b.mean()))))
    if ref_scale is not None:
        out["nrmse_reference"] = rmse / ref_scale if ref_scale > 0 else np.nan
    if rms_ref is not None:
        out["amplitude_retained"] = out["rms_amplitude"] / rms_ref if rms_ref > 0 else np.nan
    return out


def mean_dicts(ds):
    return {k: float(np.nanmean([d[k] for d in ds])) for k in ds[0]}


def topk(x, frac):
    k = max(int(np.ceil(frac * len(x))), 1)
    return np.argpartition(-np.abs(x), k - 1)[:k]


def dist_summary(x, signed):
    ax = np.abs(x)
    q = np.quantile(x, [.001, .01, .25, .5, .75, .99, .999])
    e = np.sort(x * x)[::-1]
    cs = np.cumsum(e) / e.sum() if e.sum() > 0 else np.full(len(e), np.nan)
    out = dict(n=len(x), min=float(x.min()), max=float(x.max()), median=float(q[3]), iqr=float(q[4] - q[2]),
               p01=float(q[1]), p99=float(q[5]), p001=float(q[0]), p999=float(q[6]),
               abs_p995=float(np.quantile(ax, .995)), rms=float(np.sqrt(np.mean(x * x))),
               skewness=float(skew(x)), excess_kurtosis=float(kurtosis(x)), tail_measure="absolute" if signed else "value")
    for p in TOPS:
        out[f"energy_share_top_{p * 100:g}pct"] = float(cs[max(int(np.ceil(p * len(x))), 1) - 1])
    return out


def cov_share(a, b):
    c = (a - a.mean()) * (b - b.mean())
    tot = c.sum()
    out = {}
    for p in TOPS:
        sh = [c[topk(src, p)].sum() / tot for src in (a, b)] if tot != 0 else [np.nan]
        out[f"covariance_share_top_{p * 100:g}pct"] = float(np.mean(sh))
    return out


def robust_suite(a, b, key):
    """E0-E6 + random controls. Exclusion locations / winsor thresholds from ONE subset, applied to both; averaged over
    the two defining directions (no joint threshold selection)."""
    n = len(a)
    ref = ((a + b) / 2).std()
    rms0 = np.sqrt((np.mean(a * a) + np.mean(b * b)) / 2)
    rows = [dict(config="E0", **pair_metrics(a, b, ref, rms0))]
    keeps = {}
    for name, frac in EXTREME.items():
        res = []
        for d, src in enumerate((a, b)):
            keep = np.ones(n, bool)
            keep[topk(src, frac)] = False
            keeps[name, d] = keep
            res.append(pair_metrics(a[keep], b[keep], ref, rms0))
        rows.append(dict(config=name, **mean_dicts(res)))
        rr = []
        for r in range(3):
            g = np.random.default_rng([SEED, r, int(frac * 1e4), key])
            keep = np.ones(n, bool)
            keep[g.choice(n, len(topk(a, frac)), replace=False)] = False
            rr.append(pair_metrics(a[keep], b[keep], ref, rms0))
        rows.append(dict(config="R" + name[1], **mean_dicts(rr)))
    for name, (lo, hi) in WINSOR.items():
        res = []
        for src in (a, b):
            l_, h_ = np.quantile(src, [lo, hi])
            res.append(pair_metrics(np.clip(a, l_, h_), np.clip(b, l_, h_), ref, rms0))
        rows.append(dict(config=name, **mean_dicts(res)))
    return rows, keeps


def nd(a, b):
    den = np.mean(a * a) + np.mean(b * b)
    return float(np.mean((a - b) ** 2) / den) if den > 0 else np.nan


def ident(FA, FB, sites):
    FA = FA - FA.mean(1, keepdims=True)
    FB = FB - FB.mean(1, keepdims=True)
    FA = FA / np.linalg.norm(FA, axis=1, keepdims=True)
    FB = FB / np.linalg.norm(FB, axis=1, keepdims=True)
    C = FA @ FB.T
    n = len(C)
    off = ~np.eye(n, dtype=bool)
    ss = (sites[:, None] == sites[None, :]) & off
    return dict(same_participant=float(np.mean(np.diag(C))), different_participant=float(C[off].mean()),
                differential_identifiability=float(np.mean(np.diag(C)) - C[off].mean()),
                differential_identifiability_same_site=float(np.mean(np.diag(C)) - C[ss].mean()),
                identification_accuracy=float((np.mean(C.argmax(1) == np.arange(n)) + np.mean(C.argmax(0) == np.arange(n))) / 2))


def colcorr(A, B, spearman):
    """Across-participant correlation per column (rows = participants, complete columns)."""
    if spearman:
        A, B = rankdata(A, axis=0), rankdata(B, axis=0)
    A = A - A.mean(0)
    B = B - B.mean(0)
    den = np.sqrt((A * A).sum(0) * (B * B).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (A * B).sum(0) / den, np.nan)


def chunked_colcorr(A, B, spearman, chunk=20000):
    return np.concatenate([colcorr(A[:, o:o + chunk].astype(np.float64), B[:, o:o + chunk].astype(np.float64), spearman)
                           for o in range(0, A.shape[1], chunk)])


# ============================================================================ worker
_W = {}


def worker_init(atlas, config, manifest, common_flat, reps):
    _W.update(parcels=[np.flatnonzero(r) for r in atlas], sizes=atlas.sum(1), config=config, manifest=manifest,
              common=common_flat, reps=reps)


def load_participant(pid):
    """Single 4D read per condition; Stage 2 shared-mask rules and production reproduction (feasibility code path)."""
    cfg = _W["config"]
    row = S2.load_cohort_row(pid, cfg)
    require(bool(row["censoring_paired_eligible"]), f"{pid}: not production eligible")
    start, stop = cfg["selected_window"]["start_index_inclusive"], cfg["selected_window"]["stop_index_exclusive"]
    T = stop - start
    rec = json.loads((F.PRODUCTION / pid / "processing_record.json").read_text())
    pimg = nib.load(F.PRODUCTION / pid / "shared_mask.nii.gz")
    prod = np.asarray(pimg.dataobj) > 0
    X, stats, scans, anat, paths_used = {}, {}, {}, {}, {}
    for c in S2.CONDITIONS:
        paths = S2.condition_paths(row, c, cfg)
        paths_used[c] = {k: str(v) for k, v in paths.items()}
        bold, mimg = nib.load(paths["bold"]), nib.load(paths["mask"])
        conf = pd.read_csv(paths["confounds"], sep="\t")
        S2.validate_grid(bold, mimg, pid, c, cfg)
        design = S2.build_censored_design(conf, cfg)
        nuis = []
        for mo in cfg["nuisance_model"]["motion_parameters"]:
            nuis += [mo, mo + "_derivative1", mo + "_power2", mo + "_derivative1_power2"]
        nuis += cfg["nuisance_model"]["acompcor_components"]
        matrix = conf.iloc[start:stop][nuis].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        arr = np.asarray(bold.dataobj[..., start:stop], dtype=np.float32)
        stats[c] = S2.temporal_stats(F.Mem(arr), design["usable"], 0, T, cfg["spatial_mask"]["zero_definition_absolute_bold_le"])
        anat[c] = np.asarray(mimg.dataobj) > 0
        X[c] = arr[prod].T.copy()
        scans[c] = dict(design=design, matrix=matrix, affine=bold.affine.copy())
        del arr
    sp = cfg["spatial_mask"]
    common = anat["rest"] & anat["movie"]
    rmean, rocc, rnf = stats["rest"]
    mmean, mocc, mnf = stats["movie"]
    valid = common & ~rnf & ~mnf & np.isfinite(rmean) & np.isfinite(mmean)
    rref, mref = float(np.median(rmean[valid & (rmean > 0)])), float(np.median(mmean[valid & (mmean > 0)]))
    f5 = sp["minimum_mean_bold_fraction_of_positive_median"]
    inten = valid & (rmean >= f5 * rref) & (mmean >= f5 * mref)
    final = inten & (rocc <= sp["maximum_zero_occupancy_fraction_each_condition"]) & (mocc <= sp["maximum_zero_occupancy_fraction_each_condition"])
    quality = dict(common_mask_voxels=int(common.sum()), intensity_screened_voxels=int(inten.sum()), retained_voxels=int(final.sum()),
                   retained_fraction=float(final.sum() / max(inten.sum(), 1)), rest_reference_bold=rref, movie_reference_bold=mref)
    require(np.array_equal(final, prod) and np.array_equal(scans["rest"]["affine"], pimg.affine), f"{pid}: shared mask")
    require(quality == rec["signal_quality"], f"{pid}: signal quality record")
    full = {}
    repro = {}
    for c, mean in (("rest", rmean), ("movie", mmean)):
        d = scans[c]["design"]
        u = d["usable"]
        means = mean[prod]
        V = len(means)
        sd32 = np.empty(V, np.float32)
        for o in range(0, V, S2.VOXEL_CHUNK):
            vals = X[c][u, o:o + S2.VOXEL_CHUNK].astype(np.float64)
            psc = 100.0 * (vals / means[o:o + S2.VOXEL_CHUNK][None, :] - 1.0)
            r = psc - d["q_basis"] @ (d["q_basis"].T @ psc)
            sd32[o:o + S2.VOXEL_CHUNK] = np.sqrt(np.sum(r * r, axis=0) / d["residual_df"]).astype(np.float32)
        ref = np.asarray(nib.load(F.PRODUCTION / pid / f"{c}_sd.nii.gz").dataobj)[prod]
        require((np.abs(sd32.astype(float) - ref.astype(float)) <= 2 * np.spacing(ref).astype(float)).all(), f"{pid} {c}: production PSC-SD")
        repro[c] = float(np.max(np.abs(sd32.astype(float) - ref)))
        m = means.astype(np.float64)
        full[c] = dict(m=m, sd=sd32.astype(np.float64), S=sd32.astype(np.float64) * np.abs(m) / 100.0)
    return dict(T=T, start=start, X=X, scans=scans, prod=prod, full=full, repro=repro, refs=dict(rest=rref, movie=mref),
                f5=f5, paths=paths_used, quality=quality)


def subsets(pid, L):
    """Saved original indices -> positions; verified against the deterministic regeneration and saved design summaries."""
    out, checks = {}, {}
    man = _W["manifest"][pid]
    for strat in STRATS:
        halves = F.split_positions(L["T"], strat)
        avail = {(c, h): np.intersect1d(halves[i], np.flatnonzero(L["scans"][c]["design"]["usable"]))
                 for c in S2.CONDITIONS for i, h in enumerate("AB")}
        n_star = min(len(v) for v in avail.values())
        for (c, h), v in avail.items():
            saved = man[(strat, c, h)]
            sel = np.asarray(saved["indices"]) - L["start"]
            require(np.array_equal(sel, F.thin(v, n_star)), f"{pid} {strat} {c}{h}: saved indices differ from regeneration")
            des = F.subset_design(L["scans"][c]["matrix"], sel, L["T"])
            require(des["rank"] == saved["rank"] and des["df"] == saved["residual_df"]
                    and abs(des["cond"] - saved["condition_number"]) <= 1e-6 * saved["condition_number"] + 1e-9,
                    f"{pid} {strat} {c}{h}: subset design differs")
            Xc = L["X"][c]
            sd = F.subset_sd(Xc, sel, des)          # original estimator, independent subset fit
            m = np.concatenate([Xc[sel, o:o + S2.VOXEL_CHUNK].astype(np.float64).mean(axis=0) for o in range(0, Xc.shape[1], S2.VOXEL_CHUNK)])
            S = sd * np.abs(m) / 100.0
            v0 = Xc[sel, :2000].astype(np.float64)   # direct raw-residual numerator on a block of voxels
            raw = v0 - des["q"] @ (des["q"].T @ v0)
            direct = np.sqrt(np.sum(raw * raw, axis=0) / des["df"])
            checks[(strat, c, h)] = float(np.max(np.abs(direct - S[:2000]) / np.maximum(np.abs(S[:2000]), 1e-12)))
            out[(strat, c, h)] = dict(P=sd, S=S, m=m, n=len(sel))
    require(max(checks.values()) <= 1e-8, f"{pid}: PSC numerator/denominator identity")
    return out, max(checks.values())


def spatial_context(prod):
    parcels, sizes = _W["parcels"], _W["sizes"]
    flat = np.flatnonzero(prod.ravel())
    full_flat = np.zeros(prod.size, bool)
    full_flat[flat] = True
    inter = F.interior(prod)
    is_int = inter.ravel()[flat]
    edt = ndimage.distance_transform_edt(prod, sampling=F.SPACING).ravel()[flat]
    strata = np.where(~is_int, 0, np.where(edt <= 4, 1, np.where(edt <= 6, 2, 3)))
    holes = ndimage.binary_fill_holes(prod) & ~prod
    near_hole = ndimage.binary_dilation(holes, structure=ndimage.generate_binary_structure(3, 1)).ravel()[flat] & ~is_int
    region_of = np.full(prod.size, 63)
    for r, p in enumerate(parcels):
        region_of[p] = r
    return dict(flat=flat, full_flat=full_flat, is_int=is_int, edt=edt, strata=strata, near_hole=near_hole,
                region=region_of[flat], sup=F.region_support(full_flat, parcels, sizes), parcels=parcels, sizes=sizes)


STRATA = ("shell", "interior_le4mm", "interior_4to6mm", "interior_gt6mm")


def to_vol(vec, ctx):
    v = np.zeros(ctx["full_flat"].size)
    v[ctx["flat"]] = vec
    return v


def reg_mean(vec, ctx, sup=None):
    return F.regional(to_vol(vec, ctx), ctx["sup"] if sup is None else sup)


def strata_stats(a, b, extra, ctx, keep=None):
    keep = np.ones(len(a), bool) if keep is None else keep
    eD2 = (a - b) ** 2
    tot = eD2[keep].sum()
    ext = np.zeros(len(a), bool)
    for src in (a, b):
        ext[topk(np.where(keep, src, 0), .01)] = True
    ext &= keep
    rows = []
    for s, name in enumerate(STRATA + ("interior_all",)):
        sel = (ctx["strata"] == s if s < 4 else ctx["is_int"]) & keep
        if sel.sum() < 10:
            continue
        aa, bb = a[sel], b[sel]
        rows.append(dict(stratum=name, n=int(sel.sum()), baseline_rel_median=float(np.median(extra["baseline_rel"][sel])),
                         numerator_median=float(np.median(extra["numerator"][sel])), psc_sd_median=float(np.median(extra["psc"][sel])),
                         abs_change_median=float(np.median(np.abs((aa + bb) / 2))), sq_disagreement=float(np.mean((aa - bb) ** 2)),
                         normalized_disagreement=nd(aa, bb), pearson=corr(aa, bb), spearman=rank_corr(aa, bb),
                         share_total_sq_disagreement=float(eD2[sel].sum() / tot) if tot > 0 else np.nan,
                         share_extreme_1pct=float(ext[sel].sum() / max(ext.sum(), 1))))
    return rows


def process(pid):
    t0, c0 = time.monotonic(), time.process_time()
    L = load_participant(pid)
    sub, ident_err = subsets(pid, L)
    del L["X"]
    prod = L["prod"]
    ctx = spatial_context(prod)
    full = L["full"]
    medpos = {c: float(np.median(full[c]["m"][full[c]["m"] > 0])) for c in S2.CONDITIONS}
    out = dict(participant_id=pid, production_max_abs_error=L["repro"], numerator_identity_max_rel=ident_err, paths=L["paths"],
               mask_voxels=int(len(ctx["flat"])), shell_voxels=int((~ctx["is_int"]).sum()),
               strata_voxels={n: int((ctx["strata"] == i).sum()) for i, n in enumerate(STRATA)},
               near_hole_shell=int(ctx["near_hole"].sum()), medpos=medpos, refs=L["refs"], strat={})
    base_rel_all = np.mean([full[c]["m"] / medpos[c] for c in S2.CONDITIONS], axis=0)
    key = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)
    for strat in STRATS:
        q = {(c, h): sub[(strat, c, h)] for c in S2.CONDITIONS for h in "AB"}
        R = {h: q[("rest", h)] for h in "AB"}
        M = {h: q[("movie", h)] for h in "AB"}
        DA, DB = M["A"]["P"] - R["A"]["P"], M["B"]["P"] - R["B"]["P"]
        res = dict()
        # ---- D0 reference metrics (feasibility definitions)
        res["reference"] = {"rest": F.spatial(R["A"]["P"], R["B"]["P"]), "movie": F.spatial(M["A"]["P"], M["B"]["P"]),
                            "signed": F.spatial(DA, DB, True), "absolute": F.spatial(np.abs(DA), np.abs(DB))}
        eD = DA - DB
        res["boundary_raw_ratio"] = float(np.mean(eD[~ctx["is_int"]] ** 2) / np.mean(eD[ctx["is_int"]] ** 2))
        # ---- D1 distributions, extreme influence, robust suite
        maps = {}
        for h in "AB":
            D = M[h]["P"] - R[h]["P"]
            maps.update({f"rest_psc_sd_{h}": (R[h]["P"], False), f"movie_psc_sd_{h}": (M[h]["P"], False),
                         f"signed_change_{h}": (D, True), f"absolute_change_{h}": (np.abs(D), False)})
        maps["subset_disagreement"] = (eD, True)
        res["distribution"] = {k: dist_summary(v, s) for k, (v, s) in maps.items()}
        res["cov_share"] = {"signed": cov_share(DA, DB), "rest": cov_share(R["A"]["P"], R["B"]["P"]), "movie": cov_share(M["A"]["P"], M["B"]["P"])}
        res["robust"], keeps = robust_suite(DA, DB, key)
        # ---- D2 denominators
        den = []
        for (c, h), v in q.items():
            r_ = v["m"] / medpos[c]
            row = dict(condition=c, subset=h, nonpositive=int((v["m"] <= 0).sum()), near_zero_lt1pct=int((r_ < .01).sum()),
                       below_production_5pct_reference=int((v["m"] < L["f5"] * L["refs"][c]).sum()),
                       rel_median_shell=float(np.median(r_[~ctx["is_int"]])), rel_median_interior=float(np.median(r_[ctx["is_int"]])),
                       rel_p01=float(np.quantile(r_, .01)), rel_min=float(r_.min()))
            row.update({f"below_{f * 100:g}pct": int((r_ < f).sum()) for f in DENOM_FRACS})
            den.append(row)
        for c in S2.CONDITIONS:
            r_ = full[c]["m"] / medpos[c]
            den.append(dict(condition=c, subset="full", nonpositive=int((full[c]["m"] <= 0).sum()), near_zero_lt1pct=int((r_ < .01).sum()),
                            below_production_5pct_reference=int((full[c]["m"] < L["f5"] * L["refs"][c]).sum()),
                            rel_median_shell=float(np.median(r_[~ctx["is_int"]])), rel_median_interior=float(np.median(r_[ctx["is_int"]])),
                            rel_p01=float(np.quantile(r_, .01)), rel_min=float(r_.min()),
                            **{f"below_{f * 100:g}pct": int((r_ < f).sum()) for f in DENOM_FRACS}))
            pos = (q[(c, "A")]["m"] > 0) & (q[(c, "B")]["m"] > 0)
            lr = np.abs(np.log(q[(c, "A")]["m"][pos] / q[(c, "B")]["m"][pos]))
            den.append(dict(condition=c, subset="A/B ratio", abs_log_ratio_median=float(np.median(lr)), abs_log_ratio_p99=float(np.quantile(lr, .99)),
                            abs_log_ratio_max=float(lr.max()), ratio_outside_0p5_2=int((lr > np.log(2)).sum()),
                            ratio_outside_0p9_1p11=int((lr > np.log(1 / .9)).sum())))
        lrm = np.abs(np.log(full["movie"]["m"] / full["rest"]["m"]))
        den.append(dict(condition="movie/rest", subset="full ratio", abs_log_ratio_median=float(np.median(lrm)),
                        abs_log_ratio_p99=float(np.quantile(lrm, .99)), abs_log_ratio_max=float(lrm.max()),
                        ratio_outside_0p5_2=int((lrm > np.log(2)).sum()), ratio_outside_0p9_1p11=int((lrm > np.log(1 / .9)).sum())))
        res["denominator"] = den
        # within-participant associations (voxel Spearman; aggregated across participants later)
        absD = np.abs((DA + DB) / 2)
        sub_base = np.mean([q[k]["m"] / medpos[k[0]] for k in q], axis=0)
        assoc = {}
        for reg_name, sel in (("all", np.ones(len(DA), bool)), ("shell", ~ctx["is_int"]), ("interior", ctx["is_int"])):
            a = {}
            for c in S2.CONDITIONS:
                A_, B_ = q[(c, "A")], q[(c, "B")]
                b_ = (A_["m"] + B_["m"]) / 2
                a[f"baseline_vs_psc_sd_{c}"] = rank_corr(b_[sel], ((A_["P"] + B_["P"]) / 2)[sel])
                pos = (A_["m"] > 0) & (B_["m"] > 0) & sel
                a[f"baseline_disagreement_vs_psc_disagreement_{c}"] = rank_corr(np.abs(np.log(A_["m"][pos] / B_["m"][pos])), np.abs(A_["P"] - B_["P"])[pos])
                a[f"numerator_vs_psc_sd_{c}"] = rank_corr(((A_["S"] + B_["S"]) / 2)[sel], ((A_["P"] + B_["P"]) / 2)[sel])
            a["baseline_vs_abs_change"] = rank_corr(sub_base[sel], absD[sel])
            a["baseline_vs_sq_disagreement"] = rank_corr(sub_base[sel], (eD ** 2)[sel])
            a["movie_rest_baseline_ratio_vs_abs_change"] = rank_corr(np.abs(np.log(full["movie"]["m"] / full["rest"]["m"]))[sel], absD[sel])
            assoc[reg_name] = a
        res["assoc"] = assoc
        # ---- normalization configurations (identical support: all production-mask voxels)
        def psc(v, mode, f=None, c=None):
            if mode == "N0":
                return 100 * v["S"] / np.abs(v["m"])
            if mode == "N1":
                return 100 * v["S"] / full[c]["m"]
            return 100 * v["S"] / np.maximum(v["m"], f * medpos[c])
        norm, regs, strata_rows = [], {}, []
        extra = dict(baseline_rel=sub_base, numerator=np.mean([q[k]["S"] for k in q], axis=0),
                     psc=np.mean([q[k]["P"] for k in q], axis=0))
        configs = [("N0", None), ("N1", None)] + [(f"N2_{int(f * 100)}pct", f) for f in FLOORS]
        nmaps = {}
        for name, f in configs:
            mode = name[:2]
            P = {(c, h): psc(q[(c, h)], mode, f, c) for c in S2.CONDITIONS for h in "AB"}
            a_, b_ = P[("movie", "A")] - P[("rest", "A")], P[("movie", "B")] - P[("rest", "B")]
            nmaps[name] = (a_, b_)
            affected = np.zeros(len(a_), bool)
            if f is not None:
                for k in q:
                    affected |= q[k]["m"] < f * medpos[k[0]]
            r0 = dict(config=name, **pair_metrics(a_, b_, ((DA + DB) / 2).std(), np.sqrt((np.mean(DA ** 2) + np.mean(DB ** 2)) / 2)),
                      affected_voxels=int(affected.sum()), affected_shell_fraction=float((affected & ~ctx["is_int"]).sum() / max(affected.sum(), 1)),
                      p999_abs=float(np.quantile(np.abs(a_), .999)), max_abs_vs_N0=float(np.max(np.abs(a_ - DA))))
            if name == "N0":
                r0["identity_vs_original"] = float(np.max(np.abs(a_ - DA)))
            ra, rb = [], []
            for c in S2.CONDITIONS:   # within-condition reliability under this normalization
                rr = pair_metrics(P[(c, "A")], P[(c, "B")])
                r0[f"{c}_pearson"], r0[f"{c}_spearman"] = rr["pearson"], rr["spearman"]
            norm.append(r0)
            regs[name] = (reg_mean(a_, ctx)[0], reg_mean(b_, ctx)[0])
            for row in strata_stats(a_, b_, extra, ctx):
                strata_rows.append(dict(config=name, **row))
            # chronological / temporal endpoint: N1 combined with E3 directional exclusion
            if name in ("N0", "N1"):
                e3 = []
                for d_, src in enumerate((a_, b_)):
                    keep = np.ones(len(a_), bool)
                    keep[topk(src, .01)] = False
                    e3.append(pair_metrics(a_[keep], b_[keep]))
                norm.append(dict(config=name + "+E3", **mean_dicts(e3)))
        require(nmaps["N0"][0].shape == DA.shape and np.max(np.abs(nmaps["N0"][0] - DA)) <= 1e-9 * max(1, np.abs(DA).max()),
                "N0 must reproduce the original PSC change")
        for d_ in (0, 1):   # E3 robust exclusion in boundary strata (directional, averaged at aggregation)
            for row in strata_stats(DA, DB, extra, ctx, keeps["E3", d_]):
                strata_rows.append(dict(config=f"N0+E3_dir{d_}", **row))
        # N3 numerator diagnostics
        for c in S2.CONDITIONS:
            norm.append(dict(config=f"N3_numerator_within_{c}", **pair_metrics(q[(c, "A")]["S"], q[(c, "B")]["S"])))
        nA = 100 * (M["A"]["S"] / medpos["movie"] - R["A"]["S"] / medpos["rest"])
        nB = 100 * (M["B"]["S"] / medpos["movie"] - R["B"]["S"] / medpos["rest"])
        norm.append(dict(config="N3_globally_scaled_numerator_change", **pair_metrics(nA, nB)))
        regs["N3_scaled_numerator"] = (reg_mean(nA, ctx)[0], reg_mean(nB, ctx)[0])
        # log decomposition of PSC disagreement: log(P_A/P_B) = log(S_A/S_B) - log(m_A/m_B)
        decomp = {}
        for c in S2.CONDITIONS:
            A_, B_ = q[(c, "A")], q[(c, "B")]
            ok_ = (A_["m"] > 0) & (B_["m"] > 0) & (A_["S"] > 0) & (B_["S"] > 0)
            lp, ls, lm = np.log(A_["P"][ok_] / B_["P"][ok_]), np.log(A_["S"][ok_] / B_["S"][ok_]), np.log(A_["m"][ok_] / B_["m"][ok_])
            decomp[c] = dict(var_log_psc_ratio=float(lp.var()), numerator_share=float(ls.var() / lp.var()),
                             denominator_share=float(lm.var() / lp.var()), cross_term_share=float(-2 * np.cov(ls, lm, ddof=0)[0, 1] / lp.var()),
                             median_abs_log_baseline_shift=float(np.median(np.abs(lm))), median_abs_log_numerator_shift=float(np.median(np.abs(ls))))
        res["decomposition"] = decomp
        res["normalization"], res["regional_norm"], res["strata"] = norm, regs, strata_rows
        # ---- D3 shell classification of high-disagreement voxels
        hi = np.zeros(len(eD), bool)
        hi[topk(eD, .05)] = True
        shell = ~ctx["is_int"]
        hs = hi & shell
        lowb = sub_base <= np.quantile(sub_base, .10)
        res["shell_hotspots"] = dict(top5_in_shell=float(hs.sum() / hi.sum()), shell_fraction_of_mask=float(shell.mean()),
                                     hot_shell_near_holes=float((hs & ctx["near_hole"]).sum() / max(hs.sum(), 1)),
                                     shell_near_holes_fraction=float(ctx["near_hole"].sum() / max(shell.sum(), 1)),
                                     hot_low_baseline=float((hi & lowb).sum() / hi.sum()),
                                     hot_shell_region_counts=np.bincount(ctx["region"][hs], minlength=64).tolist())
        # ---- D4 global/local + D7 absolute definitions (full support regions)
        g, regional, absdef = {}, {}, {}
        for h in "AB":
            D = M[h]["P"] - R[h]["P"]
            g[h] = dict(mean=float(D.mean()), median=float(np.median(D)), rms=float(np.sqrt(np.mean(D * D))))
            mR, rmsR = reg_mean(R[h]["P"], ctx)
            mM, rmsM = reg_mean(M[h]["P"], ctx)
            mD, rmsD = reg_mean(D, ctx)
            a1, _ = reg_mean(np.abs(D), ctx)
            absdef[h] = dict(A1=a1, A2=np.abs(mM - mR), A3=mD, A4=rmsD, A5=np.abs(rmsM - rmsR))
            require(np.all(np.nan_to_num(a1 - np.abs(mM - mR), nan=0) >= -1e-10), "A1 >= A2")
            require(np.nanmax(np.abs(mD - (mM - mR))) <= 1e-9, "Regional mean of signed difference equals difference of regional means")
            regional[h] = (mD, rmsD)
        res["global"], res["regional"], res["absdef"] = g, regional, absdef
        res["whole_brain_variability"] = float(np.mean([np.mean(v["P"]) for v in q.values()]))
        res["mean_sq_disagreement"] = float(np.mean(eD ** 2))
        res["normalized_disagreement"] = nd(DA, DB)
        out["strat"][strat] = res
        # ---- D5/D6 (distributed only)
        if strat == "distributed":
            out["scale"] = scale_analysis(DA, DB, ctx, prod, base_rel_all, keeps, pid)
    out["seconds"], out["cpu_seconds"] = time.monotonic() - t0, time.process_time() - c0
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def scale_analysis(DA, DB, ctx, prod, base_rel, keeps, pid):
    vA, vB = to_vol(DA, ctx).reshape(F.SHAPE), to_vol(DB, ctx).reshape(F.SHAPE)
    sm, valid = {}, prod.copy()
    for fw in SCALES:
        a, va = F.smooth(vA, prod, fw)
        b, vb = F.smooth(vB, prod, fw)
        sm[fw] = (a.ravel(), b.ravel())
        valid &= va & vb
    vflat = valid.ravel()
    ii = np.flatnonzero(vflat)
    ssup = F.region_support(vflat, _W["parcels"], _W["sizes"])
    L = {fw: (sm[fw][0][ii], sm[fw][1][ii]) for fw in SCALES}
    comps = {"H1": (0, 2), "H2": (2, 4), "H3": (4, 6), "H4": (6, 8)}
    C = {k: (L[x][0] - L[y][0], L[x][1] - L[y][1]) for k, (x, y) in comps.items()}
    C["H5"] = L[8.]
    recon = max(float(np.max(np.abs(sum(C[k][s] for k in C) - L[0.][s]))) for s in (0, 1))
    require(recon <= 1e-9, "Spatial-component reconstruction")
    pos = np.full(prod.size, -1)
    pos[ii] = np.arange(len(ii))
    is_int = F.interior(prod).ravel()[ii]
    a0, b0 = L[0.]
    rms0 = np.sqrt((np.mean(a0 ** 2) + np.mean(b0 ** 2)) / 2)
    base = to_vol(base_rel, ctx)[ii]
    E0 = (a0 ** 2 + b0 ** 2) / 2
    out = dict(support_voxels=len(ii), reconstruction_max_abs=recon, components={}, removed={}, fidelity={}, gauss={},
               energy_residual_fraction=float((E0.mean() - sum(((C[k][0] ** 2 + C[k][1] ** 2) / 2).mean() for k in C)) / E0.mean()))

    def boundary_ratio(a, b):
        return nd(a[~is_int], b[~is_int]) / nd(a[is_int], b[is_int]) if (~is_int).sum() > 10 else np.nan
    # E3 keep masks mapped to the smoothing support (for the robust fine-scale endpoint)
    flat_pos = np.full(prod.size, -1)
    flat_pos[ctx["flat"]] = np.arange(len(ctx["flat"]))
    km = [keeps["E3", d][flat_pos[ii]] for d in (0, 1)]
    for k, (a, b) in {**C, "fine_D_minus_L4": (a0 - L[4.][0], b0 - L[4.][1]), "broad_L4": L[4.]}.items():
        m = pair_metrics(a, b)
        m.update(relative_amplitude=m["rms_amplitude"] / rms0, sq_disagreement=float(np.mean((a - b) ** 2)),
                 normalized_disagreement=nd(a, b), boundary_nd_ratio=boundary_ratio(a, b),
                 spearman_after_E3=float(np.mean([rank_corr(a[kk], b[kk]) for kk in km])),
                 reg_A=F.regional(np.bincount(ii, weights=a, minlength=prod.size) * 1.0, ssup)[0],
                 reg_B=F.regional(np.bincount(ii, weights=b, minlength=prod.size) * 1.0, ssup)[0])
        out["components"][k] = m
    for fw in SCALES[1:]:
        ra, rb = a0 - L[fw][0], b0 - L[fw][1]
        m = pair_metrics(ra, rb)
        m.update(relative_rms_removed=m["rms_amplitude"] / rms0, original_spearman=rank_corr(a0, b0),
                 baseline_assoc=rank_corr(base, (np.abs(ra) + np.abs(rb)) / 2), boundary_rms_ratio=float(
                     np.sqrt(np.mean((ra[~is_int] ** 2 + rb[~is_int] ** 2) / 2)) / np.sqrt(np.mean((ra[is_int] ** 2 + rb[is_int] ** 2) / 2))),
                 reg_A=F.regional(np.bincount(ii, weights=ra, minlength=prod.size) * 1.0, ssup)[0],
                 reg_B=F.regional(np.bincount(ii, weights=rb, minlength=prod.size) * 1.0, ssup)[0])
        out["removed"][fw] = m
        sa, sb = L[fw]
        fid = {}
        for name, (p_, t_) in {"original A vs original B": (a0, b0), "smoothed A vs original B": (sa, b0),
                               "smoothed B vs original A": (sb, a0), "smoothed A vs smoothed B": (sa, sb)}.items():
            mm = pair_metrics(p_, t_)
            vp = p_.var()
            fid[name] = dict(pearson=mm["pearson"], spearman=mm["spearman"], rmse=mm["rmse"], mae=mm["mae"],
                             calibration_slope=float(np.mean((p_ - p_.mean()) * (t_ - t_.mean())) / vp) if vp > 0 else np.nan,
                             amplitude_retention=float(np.sqrt(np.mean(p_ ** 2)) / np.sqrt(np.mean(t_ ** 2))),
                             direction_agreement=mm["direction_agreement"], rmse_relative_to_unsmoothed=mm["rmse"] / rank_free_rmse(a0, b0))
        out["fidelity"][fw] = fid
    for fw in SCALES:
        a, b = L[fw]
        out["gauss"][fw] = dict(spearman=rank_corr(a, b), pearson=corr(a, b),
                                amplitude_retention=float(np.sqrt((np.mean(a ** 2) + np.mean(b ** 2)) / 2) / rms0),
                                reg_A=F.regional(sm[fw][0], ssup)[0], reg_B=F.regional(sm[fw][1], ssup)[0])
    out["region_eligible"] = np.array([s is not None for s in ssup])
    common = _W["common"]
    cvalid = vflat[common]
    out["common_valid"] = cvalid
    out["common_L"] = {fw: tuple(np.where(cvalid, sm[fw][s][common], np.nan).astype(np.float32) for s in (0, 1)) for fw in SCALES}
    if pid in _W["reps"]:
        z = 45
        hiv = np.zeros(len(DA))
        hiv[topk(DA, .01)] = 1
        out["figure"] = {"signed change A": to_vol(DA, ctx).reshape(F.SHAPE)[:, :, z], "relative baseline": to_vol(base_rel, ctx).reshape(F.SHAPE)[:, :, z],
                         "disagreement A-B": to_vol(DA - DB, ctx).reshape(F.SHAPE)[:, :, z], "extreme 1% (A)": to_vol(hiv, ctx).reshape(F.SHAPE)[:, :, z],
                         "4 mm smoothed A": sm[4.][0].reshape(F.SHAPE)[:, :, z], "removed by 4 mm (A)": (sm[0.][0] - sm[4.][0]).reshape(F.SHAPE)[:, :, z]}
        out["figure"] = {k: v.astype(np.float32) for k, v in out["figure"].items()}
    return out


def rank_free_rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def safe_process(pid):
    try:
        return process(pid)
    except Exception as e:
        return dict(participant_id=pid, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])


# ============================================================================ synthetic tests
def synthetic_tests():
    rng = np.random.default_rng(1)
    rows = []
    # denominator scaling and flooring
    S, m, mf = rng.uniform(1, 2, 100), rng.uniform(.01, 1, 100), rng.uniform(.5, 1, 100)
    p0, p1, p2 = 100 * S / m, 100 * S / mf, 100 * S / np.maximum(m, .1)
    ok = np.allclose(p0 * m, p1 * mf) and np.all(p2 <= p0 + 1e-12) and np.allclose(p2[m >= .1], p0[m >= .1])
    rows.append(dict(check="synthetic: PSC = 100 S/m; shared denominator and floor algebra", value=float(ok), status="PASS" if ok else "FAIL"))
    # extreme influence
    a = rng.normal(size=10000)
    b = a + rng.normal(size=10000) * 2
    a[:5] += 200
    b[:5] += 200
    r, _ = robust_suite(a, b, 1)
    r = {x["config"]: x for x in r}
    ok = r["E0"]["pearson"] > .9 and r["E1"]["pearson"] < .6 and abs(r["E1"]["spearman"] - r["E0"]["spearman"]) < .02 and \
        cov_share(a, b)["covariance_share_top_0.1pct"] > .9
    rows.append(dict(check="synthetic: 0.05% extreme voxels dominate Pearson/covariance, not Spearman; exclusion removes them",
                     value=float(r["E1"]["pearson"]), status="PASS" if ok else "FAIL"))
    # global centering
    prof = rng.normal(size=(30, 63))
    shift = rng.normal(size=(30, 1)) * 5
    A_, B_ = prof + shift + rng.normal(size=(30, 63)) * .1, prof + shift + rng.normal(size=(30, 63)) * .1
    gA, gB = A_.mean(1, keepdims=True), B_.mean(1, keepdims=True)
    ok = np.allclose((A_ - gA).mean(1), 0) and np.median(colcorr(A_ - gA, B_ - gB, True)) > .95
    rows.append(dict(check="synthetic: global centering removes participant offsets and keeps profiles", value=float(ok), status="PASS" if ok else "FAIL"))
    # across-participant voxel reliability
    X1, X2 = rng.normal(size=(40, 500)), rng.normal(size=(40, 500))
    from scipy.stats import spearmanr
    ref = np.array([spearmanr(X1[:, j], X2[:, j]).statistic for j in range(500)])
    ok = np.allclose(chunked_colcorr(X1, X2, True, 128), ref, atol=1e-12) and np.allclose(colcorr(X1, X2, False)[:3], [np.corrcoef(X1[:, j], X2[:, j])[0, 1] for j in range(3)])
    rows.append(dict(check="synthetic: chunked vectorized across-participant Spearman/Pearson = scipy", value=float(ok), status="PASS" if ok else "FAIL"))
    # component reconstruction
    vol = rng.normal(size=F.SHAPE)
    mask = np.zeros(F.SHAPE, bool)
    mask[20:70, 20:80, 20:70] = True
    Ls = {fw: F.smooth(vol, mask, fw)[0] for fw in SCALES}
    H = [Ls[0.] - Ls[2.], Ls[2.] - Ls[4.], Ls[4.] - Ls[6.], Ls[6.] - Ls[8.], Ls[8.]]
    err = float(np.max(np.abs(sum(H) - Ls[0.])[mask]))
    rows.append(dict(check="synthetic: telescoping components reconstruct D", value=err, status="PASS" if err < 1e-10 else "FAIL"))
    # absolute-change inequalities
    Mv, Rv = rng.normal(size=(63, 50)), rng.normal(size=(63, 50))
    a1, a2 = np.abs(Mv - Rv).mean(1), np.abs(Mv.mean(1) - Rv.mean(1))
    ok = np.all(a1 >= a2 - 1e-12) and np.allclose((Mv - Rv).mean(1), Mv.mean(1) - Rv.mean(1))
    rows.append(dict(check="synthetic: A1 >= A2 and mean(M-R) = mean(M)-mean(R)", value=float(ok), status="PASS" if ok else "FAIL"))
    df = pd.DataFrame(rows)
    require(df["status"].eq("PASS").all(), "Synthetic tests failed")
    return df


# ============================================================================ statistics
def boot_indices(sites, n=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.stack([F.boot_idx(sites, rng) for _ in range(n)])


def contrast_summary(name, values, sites, B, stat=np.nanmedian):
    v = np.asarray(values, float)
    pt = float(stat(v))
    bs = np.array([stat(v[b]) for b in B])
    lo_b, hi_b = ALPHA / N_CONTRASTS / 2, 1 - ALPHA / N_CONTRASTS / 2
    out = dict(contrast=name, definition=CONTRASTS.get(name, ""), estimate=pt, n_participants=int(np.isfinite(v).sum()),
               ci_low=float(np.nanquantile(bs, .025)), ci_high=float(np.nanquantile(bs, .975)),
               bonferroni_ci_low=float(np.nanquantile(bs, lo_b)), bonferroni_ci_high=float(np.nanquantile(bs, hi_b)))
    for s in np.unique(sites):
        out[f"estimate_{s}"] = float(stat(v[sites == s]))
    return out


def summarize(v):
    return F.summarize(v)


# ============================================================================ compute stage
def compute(dest, job):
    t_start = time.monotonic()
    config = S2.load_policy()
    for p, h in S2.FROZEN.items():
        require(F.sha(p) == h, f"Frozen Stage 2 input changed: {p}")
    before = {str(p): F.sha(p) for p in F.protected_inputs() + [PREV / "participant_roster.tsv", PREV / "temporal_subset_manifest.tsv.gz",
                                                       PREV / "participant_reliability.tsv", PREV / "regional_reliability.tsv",
                                                       F.__file__]}
    synth = synthetic_tests()
    roster = pd.read_csv(INPUTS / "methodological_roster_60.tsv", sep="\t")
    ids = roster["participant_id"].tolist()
    require(F.roster_sha(ids) == ROSTER_SHA and len(ids) == 60, "Frozen roster checksum")
    sc = roster["site"].value_counts().to_dict()
    require(sc == {"HBNsiteRU": 30, "HBNsiteCBIC": 30}, f"Roster composition {sc}")
    split = json.loads(F.FROZEN_SPLIT.read_text())
    dev, res_ = {r["id"] for r in split["development"]}, {r["id"] for r in split["reserve"]}
    require(set(ids) <= dev and not set(ids) & res_, "Roster must be development-only (no reserve)")
    roster.to_csv(dest / "participant_roster.tsv", sep="\t", index=False)
    man = pd.read_csv(INPUTS / "temporal_subset_manifest.tsv.gz", sep="\t", dtype={"budget": str})
    man = man[man["budget"].eq("matched")]
    require(set(man["participant_id"]) == set(ids) and len(man) == 60 * 2 * 4, "Saved matched temporal-subset manifest")
    manifest = {p: {} for p in ids}
    for r in man.itertuples(index=False):
        manifest[r.participant_id][(r.strategy, r.condition, r.subset)] = dict(
            indices=[int(x) for x in r.original_indices.split()], rank=int(r.rank), residual_df=int(r.residual_df),
            condition_number=float(r.condition_number))
    prev_cfg = json.loads((PREV / "config.json").read_text())
    reps = set(prev_cfg["representative_participants"])
    atlas = np.load(F.ATLAS, allow_pickle=False)
    labels = json.loads(F.ATLAS_PLAN.read_text())["atlas_labels"]
    masks = {p: np.asarray(nib.load(F.PRODUCTION / p / "shared_mask.nii.gz").dataobj).ravel() > 0 for p in ids}
    common_flat = np.flatnonzero(np.logical_and.reduce(list(masks.values())))
    workers = int(os.environ.get("HBN_WORKERS", "1"))
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(workers, initializer=worker_init, initargs=(atlas, config, manifest, common_flat, reps)) as pool:
        results = list(pool.imap(safe_process, ids, chunksize=1))
    wall = time.monotonic() - t0
    failed = [r for r in results if "error" in r]
    for r in failed:
        print("FAILED", r["participant_id"], r["error"], r["trace"], flush=True)
    require(not failed, f"Participant processing failures: {len(failed)}")
    print(f"processed {len(results)} participants in {wall:.0f}s", flush=True)
    # ---- across-participant voxel reliability (computed now; large arrays never checkpointed)
    voxel = voxel_reliability(results, roster, atlas, labels, common_flat)
    for r in results:
        r["scale"].pop("common_L")
        r["scale"].pop("common_valid")
    ck = dict(results=results, voxel=voxel, synth=synth, roster_sha=ROSTER_SHA, config_sha=F.sha(dest / "config.json"),
              compute_sha=COMPUTE_SHA, labels=labels, processing_wall_seconds=wall, protected_before=before,
              common_voxels=int(len(common_flat)), compute_seconds=time.monotonic() - t_start)
    tmp = dest / "checkpoint.pkl.gz.tmp"
    with gzip.open(tmp, "wb") as f:
        pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(dest / "checkpoint.pkl.gz")
    print("checkpoint written", flush=True)
    return ck


def voxel_reliability(results, roster, atlas, labels, common_flat):
    ids = [r["participant_id"] for r in results]
    sites = roster.set_index("participant_id").loc[ids, "site"].to_numpy()
    Vc = len(common_flat)
    LA = {fw: np.vstack([r["scale"]["common_L"][fw][0] for r in results]) for fw in SCALES}
    LB = {fw: np.vstack([r["scale"]["common_L"][fw][1] for r in results]) for fw in SCALES}
    valid_all = np.logical_and.reduce([r["scale"]["common_valid"] for r in results])
    # subset-specific global summaries over the FULL production mask (independent per subset)
    gA = {k: np.array([r["strat"]["distributed"]["global"]["A"][k] for r in results]) for k in ("mean", "median")}
    gB = {k: np.array([r["strat"]["distributed"]["global"]["B"][k] for r in results]) for k in ("mean", "median")}
    variants = {"original": (LA[0.], LB[0.]), "global_mean_centered": (LA[0.] - gA["mean"][:, None], LB[0.] - gB["mean"][:, None]),
                "global_median_centered": (LA[0.] - gA["median"][:, None], LB[0.] - gB["median"][:, None])}
    for fw in SCALES[1:]:
        variants[f"gaussian_{fw:g}mm"] = (LA[fw], LB[fw])
        variants[f"removed_by_{fw:g}mm"] = (LA[0.] - LA[fw], LB[0.] - LB[fw])
    region_of = np.full(atlas.shape[1], 63)
    for j in range(63):
        region_of[atlas[j]] = j
    reg_c = region_of[common_flat][valid_all]
    rows, regrows, boot = [], [], {}
    for name, (A, B) in variants.items():
        A, B = A[:, valid_all], B[:, valid_all]
        require(np.isfinite(A).all() and np.isfinite(B).all(), f"Voxel reliability support {name}")
        for sp in (True, False):
            rr = chunked_colcorr(A, B, sp)
            ok = np.isfinite(rr)
            rows.append(dict(variant=name, statistic="spearman" if sp else "pearson", common_mask_voxels=Vc,
                             analysed_voxels=int(ok.sum()), coverage_fraction=float(ok.sum() / Vc), median=float(np.median(rr[ok])),
                             q1=float(np.quantile(rr[ok], .25)), q3=float(np.quantile(rr[ok], .75)),
                             **{f"prop_ge_{t:g}": float(np.mean(rr[ok] >= t)) for t in (.5, .7, .9)}))
            if sp:
                for j in range(64):
                    s = ok & (reg_c == j)
                    if s.sum() >= 10:
                        regrows.append(dict(variant=name, region=labels[j] if j < 63 else "outside atlas", voxels=int(s.sum()),
                                            median_spearman=float(np.median(rr[s]))))
        if name == "original":
            rng = np.random.default_rng(SEED)
            meds = []
            for _ in range(VOX_BOOT):
                ii = F.boot_idx(sites, rng)
                meds.append(np.nanmedian(chunked_colcorr(A[ii], B[ii], True)))
            boot = dict(variant=name, replicates=VOX_BOOT, median_ci_low=float(np.quantile(meds, .025)), median_ci_high=float(np.quantile(meds, .975)))
    return dict(summary=pd.DataFrame(rows), regions=pd.DataFrame(regrows), boot=boot, analysed_support=int(valid_all.sum()), common=Vc)


# ============================================================================ reporting stage
def tsv(df, path):
    df.to_csv(path, sep="\t", index=False, float_format="%.6g")


def report(dest, job, ck):
    t0 = time.monotonic()
    results = ck["results"]
    roster = pd.read_csv(dest / "participant_roster.tsv", sep="\t")
    require(F.roster_sha(roster["participant_id"].tolist()) == ck["roster_sha"] == ROSTER_SHA, "Checkpoint roster")
    require(ck["config_sha"] == F.sha(dest / "config.json"), "Checkpoint configuration checksum")
    require(ck["compute_sha"] == COMPUTE_SHA, "Checkpoint implementation (compute-stage) checksum")
    ids = np.array([r["participant_id"] for r in results])
    site_of = roster.set_index("participant_id")["site"]
    sites = site_of.loc[ids].to_numpy()
    motion = roster.set_index("participant_id").loc[ids]
    labels = ck["labels"]
    B = boot_indices(sites)
    checks = ck["synth"].rename(columns={"test": "check"}).to_dict("records")

    def P(strat):
        return [r["strat"][strat] for r in results]
    # ------------------------------------------------------------ D0 reproduction
    prevp = pd.read_csv(PREV / "participant_reliability.tsv", sep="\t")
    rep_rows, perpart = [], []
    for strat in STRATS:
        sv = prevp[prevp["strategy"].eq(strat) & prevp["budget"].eq("matched")].set_index(["participant_id", "map"])
        for mp_ in ("rest", "movie", "signed", "absolute"):
            for metric in ("pearson", "spearman"):
                mine = np.array([r["strat"][strat]["reference"][mp_][metric] for r in results])
                saved = np.array([sv.loc[(p, mp_), metric] for p in ids])
                perpart.append(float(np.max(np.abs(mine - saved) / np.maximum(np.abs(saved), 1e-3))))
                rep_rows.append(dict(kind="voxel median", metric=f"{strat} {mp_} voxel {metric}", saved_exact=float(np.median(saved)),
                                     reproduced=float(np.median(mine)), max_participant_rel_error=perpart[-1]))
    prevr = pd.read_csv(PREV / "regional_reliability.tsv", sep="\t")
    for strat, lab in (("distributed", "primary: distributed blocks, independent subset regression, regional mean"),
                       ("chronological", "sensitivity: chronological halves, regional mean")):
        A = np.vstack([r["strat"][strat]["regional"]["A"][0] for r in results])
        Bm = np.vstack([r["strat"][strat]["regional"]["B"][0] for r in results])
        sp = F.colspearman(A, Bm)
        cols = np.isfinite(A).sum(0) >= F.MIN_PAIRS
        saved = prevr[prevr["analysis"].eq(lab) & prevr["type"].eq("signed")]
        rep_rows.append(dict(kind="regional median", metric=f"{strat} signed regional spearman", saved_exact=float(saved["spearman"].median()),
                             reproduced=float(np.nanmedian(sp[cols])), max_participant_rel_error=np.nan))
    assoc = pd.read_csv(PREV / "motion_support_associations.tsv", sep="\t")
    sv = assoc[assoc["reliability_measure"].eq("boundary shell / interior mean squared disagreement (D)")]["median"].iloc[0]
    rep_rows.append(dict(kind="participant median", metric="boundary/interior squared change disagreement", saved_exact=float(sv),
                         reproduced=float(np.median([r["strat"]["distributed"]["boundary_raw_ratio"] for r in results])), max_participant_rel_error=np.nan))
    gprev = pd.read_csv(PREV / "gaussian_baseline_comparison.tsv", sep="\t").set_index("fwhm_mm")
    for fw in SCALES:
        for col, key in (("voxel_signed_spearman_median", "spearman"), ("amplitude_retention_median", "amplitude_retention")):
            rep_rows.append(dict(kind="gaussian", metric=f"{fw:g} mm {key}", saved_exact=float(gprev.loc[fw, col]),
                                 reproduced=float(np.median([r["scale"]["gauss"][fw][key] for r in results])), max_participant_rel_error=np.nan))
    rep = pd.DataFrame(rep_rows)
    rep["abs_diff"] = (rep["reproduced"] - rep["saved_exact"]).abs()
    rep["tolerance"] = TOL_REF * np.maximum(1.0, rep["saved_exact"].abs())   # relative: saved tables use %.6g
    rep["status"] = np.where(rep["abs_diff"] <= rep["tolerance"], "PASS", "FAIL")
    exp = {k: v for k, v in EXPECTED.items()}
    rep["spec_rounded"] = rep["metric"].map(lambda m: next((v for k, v in exp.items() if k == m.replace(" voxel", " voxel")), np.nan))
    require(rep["status"].eq("PASS").all(), "Systematic reference reproduction failure:\n" + rep[rep["status"].ne("PASS")].to_string())
    for k, v in EXPECTED.items():
        hit = rep[rep["metric"].eq(k)]
        require(len(hit) == 1 and abs(round(hit["reproduced"].iloc[0], 4 if v < 1 else 2) - v) < (1e-4 if v < 1 else 1e-2) + 1e-9,
                f"Expected reference {k}")
    audit = pd.DataFrame([
        dict(kind="definition audit", metric="voxel-level normalized RMSE", note="RMSE(A,B) / spatial SD of the subset-average map (A+B)/2 on the same support (per participant)."),
        dict(kind="definition audit", metric="change-amplitude retention", note="sqrt(mean over support of (smoothed A^2 + smoothed B^2)/2) / same for unsmoothed, on mask ∩ kernel-mass>=0.5 at every FWHM."),
        dict(kind="definition audit", metric="regional variance retention", note="median over regions of across-participant variance of the subset-average regional mean (smoothed) / (unsmoothed)."),
        dict(kind="definition audit", metric="directional agreement", note="fraction of voxels with sign(A)=sign(B) (all voxels; a near-zero-excluded variant used |D|>=0.1 in both)."),
        dict(kind="definition audit", metric="common spatial support", note="production shared mask per participant; smoothing analyses: participant mask ∩ kernel mass>=0.5 at all FWHM for both subsets; voxel identifiability: intersection over participants."),
        dict(kind="definition audit", metric="differential identifiability", note="mean same-participant minus mean different-participant correlation of row-centred, unit-norm A vs B feature vectors (regional or common voxels)."),
        dict(kind="definition audit", metric="population-average reference similarity",
             note="ORIGINAL BEHAVIOUR (unchanged): for each participant, the 'same_participant' column is the median corr(A_i, B_i) and the "
                  "'different_participant' column is the median corr(population reference from other folds, B_i); 'differential_identifiability' "
                  "= their difference. Folds = arange(60)%5 on sorted IDs; the reference excludes the evaluated fold (self-exclusion verified). "
                  "CORRECTED INTERPRETATION: no other participant enters this row; it compares each participant's own repeat similarity with "
                  "similarity to a group-average map. It measures how much of a participant's map is shared group structure versus participant-"
                  "specific, not identification. The labels 'same/different participant' are misleading for this row and should be read as "
                  "'own repeat' and 'population reference'. Historical values are not modified."),
    ])
    tsv(pd.concat([rep, audit], ignore_index=True), dest / "reference_reproduction.tsv")
    checks.append(dict(check="reference reproduction (all tabled metrics within 1e-5; per-participant voxel metrics)", value=float(rep["abs_diff"].max()), status="PASS"))
    checks.append(dict(check="production PSC-SD reproduced within 2 float32 ULPs (max |error|)", value=float(max(max(r["production_max_abs_error"].values()) for r in results)), status="PASS"))
    checks.append(dict(check="PSC = 100*numerator/baseline identity (max relative error, direct raw-residual check)", value=float(max(r["numerator_identity_max_rel"] for r in results)), status="PASS"))
    checks.append(dict(check="saved temporal-subset indices = deterministic regeneration; subset designs refitted independently (rank, df, condition number)", value=60., status="PASS"))
    # ------------------------------------------------------------ D1
    dist_rows = []
    for strat in STRATS:
        for r in results:
            for k, v in r["strat"][strat]["distribution"].items():
                dist_rows.append(dict(participant_id=r["participant_id"], strategy=strat, map=k, **v))
    dist = pd.DataFrame(dist_rows)
    dsum = dist.drop(columns=["participant_id", "tail_measure"]).groupby(["strategy", "map"]).median().reset_index()
    tsv(pd.concat([dsum.assign(level="participant median"), dist.assign(level="participant")], ignore_index=True), dest / "intensity_distribution.tsv.gz")
    inf_rows = []
    for strat in STRATS:
        for mp_ in ("signed", "rest", "movie"):
            for p in TOPS:
                k = f"covariance_share_top_{p * 100:g}pct"
                cs = [r["strat"][strat]["cov_share"][mp_][k] for r in results]
                es = [r["strat"][strat]["distribution"]["subset_disagreement" if mp_ == "x" else
                                                        {"signed": "signed_change_A", "rest": "rest_psc_sd_A", "movie": "movie_psc_sd_A"}[mp_]][f"energy_share_top_{p * 100:g}pct"] for r in results]
                inf_rows.append(dict(strategy=strat, map=mp_, top_fraction=p, **{f"covariance_share_{a}": b for a, b in summarize(cs).items()},
                                     **{f"energy_share_subsetA_{a}": b for a, b in summarize(es).items()}))
    tsv(pd.DataFrame(inf_rows), dest / "extreme_voxel_influence.tsv")
    rob = pd.DataFrame([dict(participant_id=r["participant_id"], site=site_of[r["participant_id"]], strategy=s, **x)
                        for s in STRATS for r in results for x in r["strat"][s]["robust"]])
    rob["pearson_minus_spearman"] = rob["pearson"] - rob["spearman"]
    rsum = rob.drop(columns=["participant_id", "site"]).groupby(["strategy", "config"]).median().reset_index()
    tsv(pd.concat([rsum.assign(level="participant median"), rob.assign(level="participant")], ignore_index=True), dest / "robust_reliability.tsv.gz")

    def rv(strat, cfg_, col):
        x = rob[rob["strategy"].eq(strat) & rob["config"].eq(cfg_)].set_index("participant_id")
        return x.loc[ids, col].to_numpy()
    # ------------------------------------------------------------ D2
    den_rows = []
    for strat in STRATS:
        for r in results:
            for row in r["strat"][strat]["denominator"]:
                den_rows.append(dict(participant_id=r["participant_id"], strategy=strat, mask_voxels=r["mask_voxels"], **row))
    den = pd.DataFrame(den_rows)
    num_cols = [c for c in den.columns if c not in ("participant_id", "strategy", "condition", "subset")]
    dsum2 = den.groupby(["strategy", "condition", "subset"])[num_cols].agg(["median", "max"])
    dsum2.columns = [f"{a}_{b}" for a, b in dsum2.columns]
    as_rows = []
    for strat in STRATS:
        for reg_name in ("all", "shell", "interior"):
            for k in results[0]["strat"][strat]["assoc"][reg_name]:
                vals = [r["strat"][strat]["assoc"][reg_name][k] for r in results]
                as_rows.append(dict(strategy=strat, voxels=reg_name, association=k, **summarize(vals)))
    assoc_t = pd.DataFrame(as_rows)
    dec_rows = [dict(strategy=s, condition=c, **{k: float(np.median([r["strat"][s]["decomposition"][c][k] for r in results]))
                                                 for k in results[0]["strat"][s]["decomposition"][c]}) for s in STRATS for c in S2.CONDITIONS]
    tsv(pd.concat([dsum2.reset_index().assign(section="denominator distribution (median/max over participants)"),
                   assoc_t.assign(section="within-participant voxel Spearman association (median, participant bootstrap CI)"),
                   pd.DataFrame(dec_rows).assign(section="log decomposition of subset PSC disagreement (median shares)")], ignore_index=True),
        dest / "denominator_diagnostics.tsv")
    nrows = []
    for strat in STRATS:
        for r in results:
            for x in r["strat"][strat]["normalization"]:
                nrows.append(dict(participant_id=r["participant_id"], strategy=strat, **x))
    norm = pd.DataFrame(nrows)
    nsum = norm.drop(columns=["participant_id"]).groupby(["strategy", "config"]).median().reset_index()
    # regional reliability per normalization config (common eligible regions)
    reg_rel = []
    for strat in STRATS:
        for cfg_ in results[0]["strat"][strat]["regional_norm"]:
            A = np.vstack([r["strat"][strat]["regional_norm"][cfg_][0] for r in results])
            Bm = np.vstack([r["strat"][strat]["regional_norm"][cfg_][1] for r in results])
            cols = np.isfinite(A).all(0) & np.isfinite(Bm).all(0)
            reg_rel.append(dict(strategy=strat, config=cfg_, regional_spearman_median=float(np.median(colcorr(A[:, cols], Bm[:, cols], True))),
                                common_regions=int(cols.sum())))
    nsum = nsum.merge(pd.DataFrame(reg_rel).replace({"config": {"N3_scaled_numerator": "N3_globally_scaled_numerator_change"}}),
                      on=["strategy", "config"], how="left")
    tsv(pd.concat([nsum.assign(level="participant median"), norm.assign(level="participant")], ignore_index=True), dest / "normalization_sensitivity.tsv.gz")

    def nv(strat, cfg_, col):
        x = norm[norm["strategy"].eq(strat) & norm["config"].eq(cfg_)].set_index("participant_id")
        return x.loc[ids, col].to_numpy()
    # ------------------------------------------------------------ D3
    srows = []
    for strat in STRATS:
        for r in results:
            for x in r["strat"][strat]["strata"]:
                srows.append(dict(participant_id=r["participant_id"], strategy=strat, **x))
    st = pd.DataFrame(srows)
    st["config"] = st["config"].str.replace(r"\+E3_dir\d", "+E3", regex=True)
    st = st.groupby(["participant_id", "strategy", "config", "stratum"]).mean(numeric_only=True).reset_index()
    ssum = st.drop(columns=["participant_id"]).groupby(["strategy", "config", "stratum"]).median().reset_index()

    def nd_ratio(strat, cfg_):
        x = st[st["strategy"].eq(strat) & st["config"].eq(cfg_)].pivot(index="participant_id", columns="stratum", values="normalized_disagreement")
        return (x["shell"] / x["interior_all"]).loc[ids].to_numpy()
    ratio_rows = [dict(strategy=s, config=c, **summarize(nd_ratio(s, c))) for s in STRATS for c in ("N0", "N1", "N2_10pct", "N0+E3")]
    hot = pd.DataFrame([dict(participant_id=r["participant_id"], **{k: v for k, v in r["strat"]["distributed"]["shell_hotspots"].items()
                                                                    if k != "hot_shell_region_counts"}) for r in results])
    hot_sum = hot.drop(columns=["participant_id"]).median().to_frame("median").reset_index().rename(columns={"index": "measure"})
    rc = np.sum([r["strat"]["distributed"]["shell_hotspots"]["hot_shell_region_counts"] for r in results], axis=0)
    top_regions = pd.DataFrame(dict(region=list(labels) + ["outside atlas"], hot_shell_voxels=rc)).sort_values("hot_shell_voxels", ascending=False).head(10)
    top_regions["share"] = top_regions["hot_shell_voxels"] / rc.sum()
    tsv(pd.concat([ssum.assign(section="stratum medians"), pd.DataFrame(ratio_rows).assign(section="normalized disagreement ratio shell/interior"),
                   hot_sum.assign(section="high-disagreement (top 5% squared) voxel locations, distributed"),
                   top_regions.assign(section="regions holding high-disagreement shell voxels (pooled counts)")], ignore_index=True),
        dest / "boundary_diagnostics.tsv")
    # ------------------------------------------------------------ D4 global/local
    gl_rows, glob_rows = [], []
    gl_mats = {}
    for strat in STRATS:
        A0 = np.vstack([r["strat"][strat]["regional"]["A"][0] for r in results])
        B0 = np.vstack([r["strat"][strat]["regional"]["B"][0] for r in results])
        cols = np.isfinite(A0).all(0) & np.isfinite(B0).all(0)
        A0, B0 = A0[:, cols], B0[:, cols]
        g = {h: {k: np.array([r["strat"][strat]["global"][h][k] for r in results]) for k in ("mean", "median", "rms")} for h in "AB"}
        for k in ("mean", "median", "rms"):
            a, b = g["A"][k], g["B"][k]
            glob_rows.append(dict(strategy=strat, measure=f"global {k} signed change", spearman=rank_corr(a, b), pearson=corr(a, b), icc_a1=F.icc_a1(a, b)))
        mA, mB = A0.mean(1, keepdims=True), B0.mean(1, keepdims=True)
        sA, sB = A0.std(1, keepdims=True), B0.std(1, keepdims=True)
        mats = {"L0": (A0, B0), "L1": (A0 - g["A"]["mean"][:, None], B0 - g["B"]["mean"][:, None]),
                "L2": (A0 - g["A"]["median"][:, None], B0 - g["B"]["median"][:, None]), "L3": (A0 - mA, B0 - mB),
                "L4": ((A0 - mA) / np.where(sA > 1e-8, sA, np.nan), (B0 - mB) / np.where(sB > 1e-8, sB, np.nan))}
        require(np.allclose(mats["L3"][0].mean(1), 0) and np.allclose(mats["L1"][0] + g["A"]["mean"][:, None], A0), "Global centering")
        gl_mats[strat] = mats
        avg_g = (g["A"]["mean"] + g["B"]["mean"]) / 2
        for name, (a, b) in mats.items():
            sp_ = colcorr(a, b, True)
            pe_ = colcorr(a, b, False)
            icc = [F.icc_a1(a[:, j], b[:, j]) for j in range(a.shape[1])]
            avg = (a + b) / 2
            prof = [corr(a[i], b[i]) for i in range(len(a))]
            r2 = [np.corrcoef(avg[:, j], avg_g)[0, 1] ** 2 for j in range(a.shape[1])]
            row = dict(strategy=strat, config=name, participants=len(a), regions=a.shape[1], regional_spearman_median=float(np.median(sp_)),
                       regional_pearson_median=float(np.median(pe_)), icc_a1_median=float(np.median(icc)),
                       between_participant_var_median=float(np.median(avg.var(0, ddof=1))),
                       within_participant_profile_similarity_median=float(np.nanmedian(prof)),
                       variance_associated_with_global_mean_r2_median=float(np.median(r2)),
                       near_zero_profile_variance=int(((sA <= 1e-8) | (sB <= 1e-8)).sum()) if name == "L4" else 0,
                       **{f"identifiability_{k}": v for k, v in ident(a.copy(), b.copy(), sites).items()})
            for s in np.unique(sites):
                row[f"regional_spearman_median_{s}"] = float(np.median(colcorr(a[sites == s], b[sites == s], True)))
            gl_rows.append(row)
    gl = pd.DataFrame(gl_rows)
    tsv(pd.concat([gl.assign(section="regional configurations"), pd.DataFrame(glob_rows).assign(section="global summary reliability")],
                  ignore_index=True), dest / "global_local_reliability.tsv")
    # ------------------------------------------------------------ D4 voxel across-participant
    vx = ck["voxel"]
    tsv(pd.concat([vx["summary"].assign(section="whole brain"), vx["regions"].assign(section="by region"),
                   pd.DataFrame([vx["boot"]]).assign(section=f"bootstrap ({VOX_BOOT} site-stratified replicates; descriptive)")], ignore_index=True),
        dest / "voxel_across_participant_reliability.tsv")
    # ------------------------------------------------------------ D5 / D6
    sc_rows = []
    fd = motion["movie_mean_fd"].to_numpy()
    for k in results[0]["scale"]["components"]:
        vals = {m: np.array([r["scale"]["components"][k][m] for r in results]) for m in
                ("pearson", "spearman", "spearman_after_E3", "rms_amplitude", "relative_amplitude", "sq_disagreement", "covariance",
                 "normalized_disagreement", "boundary_nd_ratio", "direction_agreement")}
        A = np.vstack([r["scale"]["components"][k]["reg_A"] for r in results])
        Bm = np.vstack([r["scale"]["components"][k]["reg_B"] for r in results])
        cols = np.isfinite(A).all(0) & np.isfinite(Bm).all(0)
        row = dict(component=k, **{f"{m}_median": float(np.nanmedian(v)) for m, v in vals.items()},
                   spearman_ci=str([round(x, 4) for x in (summarize(vals["spearman"])["median_ci_low"], summarize(vals["spearman"])["median_ci_high"])]),
                   regional_between_var_median=float(np.median(((A[:, cols] + Bm[:, cols]) / 2).var(0, ddof=1))),
                   regional_across_participant_spearman_median=float(np.median(colcorr(A[:, cols], Bm[:, cols], True))),
                   motion_assoc_spearman_movie_fd_vs_sq_disagreement=rank_corr(fd, vals["sq_disagreement"]),
                   motion_assoc_spearman_movie_fd_vs_spearman=rank_corr(fd, vals["spearman"]))
        sc_rows.append(row)
    sc = pd.DataFrame(sc_rows)
    sc["energy_residual_fraction_median"] = float(np.median([r["scale"]["energy_residual_fraction"] for r in results]))
    tsv(sc, dest / "spatial_scale_reliability.tsv")
    rm_rows = []
    for fw in SCALES[1:]:
        vals = {m: np.array([r["scale"]["removed"][fw][m] for r in results]) for m in
                ("pearson", "spearman", "covariance", "relative_rms_removed", "original_spearman", "baseline_assoc", "boundary_rms_ratio")}
        A = np.vstack([r["scale"]["removed"][fw]["reg_A"] for r in results])
        Bm = np.vstack([r["scale"]["removed"][fw]["reg_B"] for r in results])
        cols = np.isfinite(A).all(0) & np.isfinite(Bm).all(0)
        vrow = vx["summary"][vx["summary"]["variant"].eq(f"removed_by_{fw:g}mm") & vx["summary"]["statistic"].eq("spearman")]
        rm_rows.append(dict(fwhm_mm=fw, **{f"{m}_median": float(np.median(v)) for m, v in vals.items()},
                            spearman_minus_original_median=float(np.median(vals["spearman"] - vals["original_spearman"])),
                            regional_across_participant_spearman_median=float(np.median(colcorr(A[:, cols], Bm[:, cols], True))),
                            voxel_across_participant_spearman_median=float(vrow["median"].iloc[0]),
                            motion_assoc_movie_fd_vs_removed_spearman=rank_corr(fd, vals["spearman"]),
                            amplitude_retention_median=float(np.median([r["scale"]["gauss"][fw]["amplitude_retention"] for r in results]))))
    tsv(pd.DataFrame(rm_rows), dest / "removed_component_reliability.tsv")
    fid_rows = []
    for fw in SCALES[1:]:
        for name in results[0]["scale"]["fidelity"][fw]:
            vals = pd.DataFrame([r["scale"]["fidelity"][fw][name] for r in results])
            fid_rows.append(dict(fwhm_mm=fw, comparison=name, **vals.median().to_dict()))
    # individual-difference preservation
    sm_ok = results
    reg_ok = np.all([r["scale"]["region_eligible"] for r in sm_ok], axis=0)
    base_avg = None
    for fw in SCALES:
        A = np.vstack([r["scale"]["gauss"][fw]["reg_A"] for r in sm_ok])[:, reg_ok]
        Bm = np.vstack([r["scale"]["gauss"][fw]["reg_B"] for r in sm_ok])[:, reg_ok]
        avg = (A + Bm) / 2
        if fw == 0:
            base_avg = avg
        # participant-specific component (self-excluded population reference)
        tot = avg.sum(0)
        devA = A - (tot - avg) / (len(avg) - 1)
        devB = Bm - (tot - avg) / (len(avg) - 1)
        fid_rows.append(dict(fwhm_mm=fw, comparison="individual-difference preservation (regional)",
                             regional_variance_retention=float(np.median(avg.var(0, ddof=1) / base_avg.var(0, ddof=1))),
                             regional_rank_preservation=float(np.median(colcorr(avg, base_avg, True))),
                             amplitude_retention=float(np.median([r["scale"]["gauss"][fw]["amplitude_retention"] for r in sm_ok])),
                             participant_specific_rms_fraction=float(np.median(np.sqrt((devA ** 2 + devB ** 2).mean(1) / 2) / np.sqrt((A ** 2 + Bm ** 2).mean(1) / 2))),
                             participant_specific_reproducibility=float(np.median([corr(devA[i], devB[i]) for i in range(len(A))])),
                             **ident(A.copy(), Bm.copy(), sites)))
    tsv(pd.DataFrame(fid_rows), dest / "smoothing_fidelity.tsv")
    # ------------------------------------------------------------ D7
    ab_rows = []
    for strat in STRATS:
        A_ = {k: np.vstack([r["strat"][strat]["absdef"]["A"][k] for r in results]) for k in ("A1", "A2", "A3", "A4", "A5")}
        B_ = {k: np.vstack([r["strat"][strat]["absdef"]["B"][k] for r in results]) for k in ("A1", "A2", "A3", "A4", "A5")}
        cols = np.all([np.isfinite(v).all(0) for v in list(A_.values()) + list(B_.values())], axis=0)
        A_["cancellation"] = A_["A1"] - A_["A2"]
        B_["cancellation"] = B_["A1"] - B_["A2"]
        A_["directional_consistency_ratio"] = np.where(A_["A1"] > 0, A_["A2"] / A_["A1"], np.nan)
        B_["directional_consistency_ratio"] = np.where(B_["A1"] > 0, B_["A2"] / B_["A1"], np.nan)
        wbv = np.array([r["strat"][strat]["whole_brain_variability"] for r in results])
        dis = np.array([r["strat"][strat]["mean_sq_disagreement"] for r in results])
        for k in A_:
            a, b = A_[k][:, cols], B_[k][:, cols]
            avg = (a + b) / 2
            pm = avg.mean(1)
            ab_rows.append(dict(strategy=strat, representation=k, regions=int(cols.sum()),
                                regional_spearman_median=float(np.nanmedian(colcorr(a, b, True))),
                                icc_a1_median=float(np.nanmedian([F.icc_a1(a[:, j], b[:, j]) for j in range(a.shape[1])])),
                                between_participant_var_median=float(np.median(avg.var(0, ddof=1))), participant_mean_value_median=float(np.median(pm)),
                                assoc_whole_brain_variability=rank_corr(pm, wbv), assoc_movie_fd=rank_corr(pm, motion["movie_mean_fd"].to_numpy()),
                                assoc_rest_fd=rank_corr(pm, motion["rest_mean_fd"].to_numpy()),
                                assoc_movie_retained=rank_corr(pm, motion["movie_usable_frames"].to_numpy()),
                                assoc_sq_disagreement=rank_corr(pm, dis)))
    tsv(pd.DataFrame(ab_rows), dest / "absolute_change_comparison.tsv")
    checks.append(dict(check="absolute-change identities A1>=A2 and regional mean(M-R)=mean(M)-mean(R) (all participants/regions/subsets)", value=60., status="PASS"))
    # ------------------------------------------------------------ primary contrasts
    gap0 = rv("distributed", "E0", "pearson_minus_spearman")
    gap3 = rv("distributed", "E3", "pearson_minus_spearman")
    c_rows = [contrast_summary("C1", gap3 - gap0, sites, B),
              contrast_summary("C2", nv("chronological", "N1", "pearson") - nv("chronological", "N0", "pearson"), sites, B),
              contrast_summary("C3", nd_ratio("distributed", "N0"), sites, B)]
    a0, b0 = gl_mats["distributed"]["L0"]
    a1, b1 = gl_mats["distributed"]["L1"]

    def c4(ii):
        return np.median(colcorr(a1[ii], b1[ii], True)) - np.median(colcorr(a0[ii], b0[ii], True))
    est = c4(np.arange(len(ids)))
    bs = np.array([c4(b) for b in B])
    lo_b, hi_b = ALPHA / N_CONTRASTS / 2, 1 - ALPHA / N_CONTRASTS / 2
    r4 = dict(contrast="C4", definition=CONTRASTS["C4"], estimate=float(est), n_participants=len(ids),
              ci_low=float(np.quantile(bs, .025)), ci_high=float(np.quantile(bs, .975)),
              bonferroni_ci_low=float(np.quantile(bs, lo_b)), bonferroni_ci_high=float(np.quantile(bs, hi_b)))
    for s in np.unique(sites):
        ss = np.flatnonzero(sites == s)
        r4[f"estimate_{s}"] = float(c4(ss))
    c_rows.append(r4)
    comp = {k: np.array([r["scale"]["components"][k]["spearman"] for r in results]) for k in ("fine_D_minus_L4", "broad_L4")}
    c_rows.append(contrast_summary("C5", comp["fine_D_minus_L4"] - comp["broad_L4"], sites, B))
    rem4 = np.array([r["scale"]["removed"][4.]["spearman"] for r in results])
    orig4 = np.array([r["scale"]["removed"][4.]["original_spearman"] for r in results])
    c_rows.append(contrast_summary("C6", rem4, sites, B))
    c6b = contrast_summary("C6", rem4 - orig4, sites, B)
    c6b["contrast"], c6b["definition"] = "C6b (secondary)", "removed-by-4mm Spearman minus original-map Spearman (same support)"
    c_rows.append(c6b)
    contr = pd.DataFrame(c_rows)
    contr["reference_value"] = [float(np.median(gap0)), float(np.median(nv("chronological", "N0", "pearson"))), np.nan,
                                float(np.median(colcorr(a0, b0, True))), float(np.median(comp["broad_L4"])), float(np.median(orig4)), np.nan]
    contr["multiplicity"] = ["Bonferroni over 6 primary contrasts"] * 6 + ["exploratory"]
    tsv(contr, dest / "paired_diagnostic_comparisons.tsv")
    # ------------------------------------------------------------ decision
    gap_red = -contr.loc[0, "estimate"] / max(np.median(gap0), 1e-12)
    fine_e3 = float(np.median([r["scale"]["components"]["fine_D_minus_L4"]["spearman_after_E3"] for r in results]))
    amp4 = float(np.median([r["scale"]["gauss"][4.]["amplitude_retention"] for r in results]))
    chrono_gap = float(np.median(nv("distributed", "N1+E3", "spearman")) - np.median(nv("chronological", "N1+E3", "spearman")))
    flags = dict(tail=bool(gap_red >= .5), normalization=bool(contr.loc[1, "estimate"] >= .15), boundary=bool(contr.loc[2, "estimate"] > 2),
                 global_=bool(contr.loc[3, "estimate"] <= -.15), fine_unstable=bool(fine_e3 < .60),
                 removed_reproducible=bool(contr.loc[5, "ci_low"] > .30 and amp4 < .80), temporal=bool(chrono_gap >= .10))
    cats = []
    A_ = flags["tail"] or flags["normalization"]
    if A_:
        cats.append("A")
    if flags["fine_unstable"] and flags["removed_reproducible"] and not A_:
        cats.append("B")
    if flags["global_"] or (not flags["fine_unstable"] and not flags["removed_reproducible"]):
        cats.append("C")
    if flags["temporal"]:
        cats.append("D")
    category = cats[0] if len(cats) == 1 else "E"
    decision = dict(previous_regional_decision="Category C (job 9128063) — preserved, not reinterpreted",
                    category=category, contributing_categories=cats, flags=flags,
                    quantities=dict(gap_reduction_fraction=gap_red, fine_scale_spearman_after_E3=fine_e3, amplitude_retention_4mm=amp4,
                                    chronological_minus_distributed_gap_N1_E3=chrono_gap,
                                    **{r_["contrast"]: dict(estimate=r_["estimate"], ci=[r_["ci_low"], r_["ci_high"]],
                                                            bonferroni_ci=[r_["bonferroni_ci_low"], r_["bonferroni_ci_high"]]) for r_ in c_rows}),
                    rules=DECISION_RULES,
                    caveat="Diagnostic within-recording evidence from 60 participants; new hypotheses motivated by job 9128063, not independent "
                           "confirmation. Improved within-recording agreement does not establish ground-truth accuracy.")
    (dest / "diagnostic_decision.json").write_text(json.dumps(F_clean(decision), indent=2))
    # ------------------------------------------------------------ figures, verification, report
    figures(dest, rob, norm, st, gl, sc, pd.DataFrame(rm_rows), pd.DataFrame(ab_rows), assoc_t, results, ck)
    after = {p: F.sha(Path(p)) for p in ck["protected_before"]}
    changed = [p for p in after if after[p] != ck["protected_before"][p]]
    require(not changed, f"Protected inputs changed: {changed}")
    checks += [
        dict(check="protected inputs unchanged (Stage 2, frozen split, adapter, phenotype, QC, atlas, previous tables, feasibility code)", value=float(len(after)), status="PASS"),
        dict(check="roster sha256 = frozen value; 30 RU / 30 CBIC; development-only (no reserve IDs)", value=60., status="PASS"),
        dict(check="no psychopathology outcomes read (roster columns only; development adapter not read)", value=0., status="PASS"),
        dict(check="spatial-component reconstruction max |error|", value=float(max(r["scale"]["reconstruction_max_abs"] for r in results)), status="PASS"),
        dict(check="N0 reproduces original subset PSC change (max |error|)", value=float(nv("distributed", "N0", "identity_vs_original").max()), status="PASS"),
        dict(check="identical support for paired normalization comparisons (all production-mask voxels)", value=1., status="PASS"),
        dict(check="directional extreme/winsor thresholds defined from one subset only, averaged over both directions", value=1., status="PASS"),
        dict(check="boundary strata: shell = mask − 6-neighbour interior; EDT (2 mm sampling) to nearest non-mask voxel", value=1., status="PASS"),
        dict(check="bootstrap alignment: participant maps resampled together, site-stratified", value=float(BOOT), status="PASS"),
        dict(check="global summaries computed independently per subset", value=1., status="PASS"),
        dict(check="population references self-excluded (leave-one-out regional reference in preservation analysis)", value=1., status="PASS"),
        dict(check="metric recalculation: reproduced feasibility metrics recomputed independently from in-memory maps", value=float(rep["abs_diff"].max()), status="PASS"),
    ]
    ver = pd.DataFrame(checks)
    require(ver["status"].eq("PASS").all(), "Verification failed")
    tsv(ver, dest / "verification.tsv")
    write_report(dest, job, ck, rep, dsum, pd.DataFrame(inf_rows), rsum, dsum2, assoc_t, nsum, ssum, pd.DataFrame(ratio_rows), hot_sum,
                 top_regions, gl, pd.DataFrame(glob_rows), vx, sc, pd.DataFrame(rm_rows), pd.DataFrame(fid_rows), pd.DataFrame(ab_rows), contr,
                 decision, pd.DataFrame(dec_rows))
    return dict(category=category, report_seconds=time.monotonic() - t0)


def F_clean(o):
    if isinstance(o, dict):
        return {k: F_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [F_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def figures(dest, rob, norm, st, gl, sc, rm, ab, assoc_t, results, ck):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = dest / "figures"
    fd.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(fd / f"{name}.png", dpi=110)
        plt.close(fig)
    # 1 Pearson vs Spearman before/after exclusion
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for a, s in zip(ax, STRATS):
        for cfg_, col in (("E0", "#444444"), ("E3", "#c0392b")):
            x = rob[rob["strategy"].eq(s) & rob["config"].eq(cfg_)]
            a.scatter(x["spearman"], x["pearson"], s=14, color=col, label=cfg_)
        a.plot([0, 1], [0, 1], color=".7", lw=.8)
        a.set(title=s, xlabel="voxel Spearman (signed change)", ylabel="voxel Pearson")
        a.legend()
    save(fig, "01_pearson_vs_spearman_extreme_exclusion")
    # 2 energy and covariance share
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for s, ls in zip(STRATS, ("-", "--")):
        e = [np.median([r["strat"][s]["distribution"]["signed_change_A"][f"energy_share_top_{p * 100:g}pct"] for r in results]) for p in TOPS]
        c = [np.median([r["strat"][s]["cov_share"]["signed"][f"covariance_share_top_{p * 100:g}pct"] for r in results]) for p in TOPS]
        ax.plot([p * 100 for p in TOPS], e, ls, marker="o", color="#287271", label=f"energy share ({s})")
        ax.plot([p * 100 for p in TOPS], c, ls, marker="s", color="#c0392b", label=f"covariance share ({s})")
    ax.plot([p * 100 for p in TOPS], [p for p in TOPS], color=".6", lw=.8, label="proportional")
    ax.set(xscale="log", xlabel="most extreme voxels (%)", ylabel="share (participant median)")
    ax.legend(fontsize=7)
    save(fig, "02_extreme_voxel_energy_covariance")
    # 3 denominator vs disagreement associations
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    a_ = assoc_t[assoc_t["voxels"].eq("all")]
    for i, s in enumerate(STRATS):
        x = a_[a_["strategy"].eq(s)]
        ax.barh(np.arange(len(x)) + i * .4, x["median"], height=.4, label=s)
    ax.set_yticks(np.arange(len(x)) + .2, x["association"], fontsize=7)
    ax.axvline(0, color=".3", lw=.7)
    ax.set(xlabel="within-participant voxel Spearman (median)")
    ax.legend()
    save(fig, "03_denominator_associations")
    # 4 normalization sensitivity
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for a, met in zip(ax, ("pearson", "spearman")):
        x = norm.groupby(["strategy", "config"])[met].median().unstack(0)
        x = x.loc[[c for c in ("N0", "N1", "N2_5pct", "N2_10pct", "N2_20pct", "N0+E3", "N1+E3") if c in x.index]]
        x.plot.bar(ax=a, rot=30)
        a.set(title=f"signed voxel {met}", ylabel="participant median")
    save(fig, "04_normalization_sensitivity")
    # 5 boundary distance
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for cfg_ in ("N0", "N1", "N2_10pct", "N0+E3"):
        x = st[st["strategy"].eq("distributed") & st["config"].eq(cfg_)].groupby("stratum")["normalized_disagreement"].median().reindex(list(STRATA))
        ax.plot(range(4), x.to_numpy(), marker="o", label=cfg_)
    ax.set_xticks(range(4), ["shell", "≤4 mm", "4–6 mm", ">6 mm"])
    ax.set(ylabel="normalized disagreement (median)", xlabel="distance stratum")
    ax.legend()
    save(fig, "05_boundary_distance_disagreement")
    # 6 global vs local
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    gl.pivot(index="config", columns="strategy", values="regional_spearman_median").plot.bar(ax=ax, rot=0)
    ax.set(ylabel="median regional across-participant Spearman", ylim=(0, 1))
    save(fig, "06_global_vs_local_regional")
    # 7 scales
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(sc["component"], sc["spearman_median"], color="#3a6ea5", label="within-participant voxel Spearman")
    ax.plot(sc["component"], sc["relative_amplitude_median"], "o-", color="#c0392b", label="relative RMS amplitude")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    save(fig, "07_spatial_scale_reliability")
    # 8 removed components
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    ax.plot(rm["fwhm_mm"], rm["spearman_median"], "o-", label="removed component Spearman (A vs B)")
    ax.plot(rm["fwhm_mm"], rm["original_spearman_median"], "s--", label="original map Spearman")
    ax.plot(rm["fwhm_mm"], rm["amplitude_retention_median"], "^-", label="smoothed amplitude retention")
    ax.set(xlabel="FWHM (mm)", ylim=(0, 1))
    ax.legend(fontsize=8)
    save(fig, "08_removed_component_reproducibility")
    # 9 absolute definitions
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ab.pivot(index="representation", columns="strategy", values="regional_spearman_median").plot.bar(ax=ax, rot=30)
    ax.set(ylabel="median regional across-participant Spearman")
    save(fig, "09_absolute_change_definitions")
    # 10 representative slices (predefined motion strata from job 9128063)
    reps = [r for r in results if "figure" in r["scale"]]
    if reps:
        keys = list(reps[0]["scale"]["figure"])
        fig, axs = plt.subplots(len(reps), len(keys), figsize=(2.2 * len(keys), 2.4 * len(reps)), layout="constrained", squeeze=False)
        lim = {k: np.nanpercentile(np.abs(np.concatenate([r["scale"]["figure"][k].ravel() for r in reps])), 99) for k in keys}
        for i, r in enumerate(reps):
            for j, k in enumerate(keys):
                im = r["scale"]["figure"][k]
                cm = "viridis" if k in ("relative baseline", "extreme 1% (A)") else "RdBu_r"
                vmin = 0 if cm == "viridis" else -lim[k]
                axs[i, j].imshow(np.rot90(im), cmap=cm, vmin=vmin, vmax=lim[k] if lim[k] > 0 else 1)
                axs[i, j].axis("off")
                if i == 0:
                    axs[i, j].set_title(k, fontsize=8)
            axs[i, 0].text(-5, 45, f"motion stratum {i + 1}", rotation=90, fontsize=7, va="center")
        save(fig, "10_representative_slices_z45")


def write_report(dest, job, ck, rep, dsum, inf, rsum, dsum2, assoc_t, nsum, ssum, ratio, hot_sum, top_regions, gl, glob, vx, sc, rm, fid, ab,
                 contr, decision, dec):
    def md(df):
        if not len(df):
            return "_none_"
        def cell(v):
            if isinstance(v, (float, np.floating)):
                return "—" if not np.isfinite(v) else f"{v:.4g}"
            return str(v).replace("|", "/")
        return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                         ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])
    S = [f"# Fine-grained PSC-SD reconfiguration reliability — diagnostics (`{EXPERIMENT}`, job {job})",
         f"60 participants (frozen roster {ROSTER_SHA[:12]}…; 30 RU, 30 CBIC), saved temporal-subset indices from job 9128063, original "
         "Stage 2 motion censoring, independent subset nuisance fits, production shared masks. The previous **Category C** regional decision "
         "is preserved. Diagnostic, within-recording evidence; the six primary contrasts are new hypotheses motivated by job 9128063.",
         "## D0 Reference reproduction\n\n" + md(rep[["metric", "spec_rounded", "saved_exact", "reproduced", "abs_diff", "status"]]),
         "Population-average control audit: the historical `same_participant` / `different_participant` columns of the population-control "
         "row are each participant's own A–B similarity and the similarity of a fold-excluded group-average map to subset B. No other "
         "participant enters that row, so it is not identification evidence; it indicates how much of each map is shared group structure. "
         "Historical values are unchanged (see `reference_reproduction.tsv`).",
         "PSC normalization (frozen Stage 2): baseline = voxel mean of raw BOLD over the retained (motion-censored) frames of the selected "
         "window, computed **before** nuisance regression; PSC = 100·(x/baseline − 1); residual = projection onto the orthogonal complement "
         "of the censored design (intercept, trend, motion expansions, aCompCor); PSC-SD = sqrt(RSS/df). No explicit denominator floor: "
         "the only safeguard is the full-recording shared-mask criterion (mean ≥ 5% of the participant's positive median in **both** "
         "conditions, zero occupancy ≤ 1%). Subsets use the mean over their own frames. Because the design has an intercept, "
         "PSC-SD = 100·S/|baseline| exactly (S = raw residual SD), verified directly.",
         "## D1 Extreme intensities\n\n" + md(inf[inf["map"].eq("signed")][["strategy", "top_fraction", "covariance_share_median", "energy_share_subsetA_median"]]),
         md(rsum[["strategy", "config", "pearson", "spearman", "pearson_minus_spearman", "rmse", "nrmse_reference", "nrmse_retained", "direction_agreement", "amplitude_retained", "n"]]),
         "R1–R4 are random removals matched to E1–E4 (seed 41973, three realizations).",
         "## D2 Denominators and normalization\n\n" + md(dsum2.reset_index().filter(regex="strategy|condition|subset|below_|nonpositive|production|rel_median|abs_log")),
         md(assoc_t[assoc_t["voxels"].eq("all")][["strategy", "association", "median", "median_ci_low", "median_ci_high"]]),
         "Log decomposition of subset PSC-SD disagreement, log(P_A/P_B) = log(S_A/S_B) − log(m_A/m_B):\n\n" + md(dec),
         md(nsum[[c for c in ("strategy", "config", "pearson", "spearman", "rmse", "nrmse_reference", "rms_amplitude", "affected_voxels",
                              "affected_shell_fraction", "regional_spearman_median", "rest_pearson", "movie_pearson") if c in nsum.columns]]),
         "N1 is a shared-denominator diagnostic: both estimates use the complete recording's baseline, so improved agreement is not "
         "independent measurement reliability. N3 within-condition rows compare numerators only; the cross-condition N3 row uses one "
         "participant-level scaling per condition (median full-recording baseline) and is not equivalent to PSC-SD change.",
         "## D3 Boundary\n\n" + md(ratio[["strategy", "config", "median", "q1", "q3", "median_ci_low", "median_ci_high"]]),
         md(ssum[ssum["strategy"].eq("distributed") & ssum["config"].eq("N0")].drop(columns=["strategy", "config", "section"], errors="ignore")),
         md(hot_sum), md(top_regions),
         "## D4 Global versus local\n\n" + md(gl[["strategy", "config", "regional_spearman_median", "regional_pearson_median", "icc_a1_median",
                                                 "between_participant_var_median", "within_participant_profile_similarity_median",
                                                 "variance_associated_with_global_mean_r2_median", "identifiability_differential_identifiability",
                                                 "near_zero_profile_variance"] + [c for c in gl.columns if c.startswith("regional_spearman_median_HBN")]]),
         md(glob), "Global centering is not nuisance removal; global change may be physiological.",
         f"Across-participant voxel reliability (common support {vx['analysed_support']:,} of {vx['common']:,} common-mask voxels):\n\n" +
         md(vx["summary"]) + f"\n\nOriginal-map whole-brain median Spearman bootstrap ({VOX_BOOT} replicates, descriptive): "
         f"[{vx['boot'].get('median_ci_low', np.nan):.4f}, {vx['boot'].get('median_ci_high', np.nan):.4f}].",
         "## D5 Spatial scales (H1 = D−L2, H2 = L2−L4, H3 = L4−L6, H4 = L6−L8, H5 = L8; operational, non-orthogonal)\n\n" +
         md(sc[["component", "spearman_median", "spearman_after_E3_median", "pearson_median", "relative_amplitude_median", "normalized_disagreement_median",
                "boundary_nd_ratio_median", "regional_across_participant_spearman_median", "motion_assoc_spearman_movie_fd_vs_sq_disagreement"]]) +
         f"\n\nMedian reconstruction-energy residual (1 − ΣH²/D², cross-component covariance): {sc['energy_residual_fraction_median'].iloc[0]:.4f}.",
         "## D6 What smoothing removes\n\n" + md(rm) + "\n\n" + md(fid),
         "The opposite subset is not ground truth. Reproducible removed structure may be biological or a stable artifact.",
         "## D7 Absolute-change definitions\n\n" + md(ab),
         "## Primary diagnostic contrasts\n\n" + md(contr.drop(columns=["definition"])) + "\n\n" +
         "\n".join(f"- **{k}**: {v}" for k, v in CONTRASTS.items()) + f"\n\nBootstrap: {BOOT_RULE}",
         "## Diagnostic decision\n\n```json\n" + json.dumps(F_clean(decision), indent=2) + "\n```",
         "## Verification\n\n" + md(pd.read_csv(dest / "verification.tsv", sep="\t"))]
    (dest / "report.md").write_text("\n\n".join(S) + "\n")


# ============================================================================ entry points
COMPUTE_SHA = sha_text("".join(inspect.getsource(f) for f in (
    pair_metrics, robust_suite, load_participant, subsets, spatial_context, strata_stats, process, scale_analysis, voxel_reliability, compute)))


def write_config(dest, job):
    cfg = dict(experiment=EXPERIMENT, job_id=job, roster_sha256=ROSTER_SHA, previous_job="9128063", seed=SEED, bootstrap=BOOT,
               primary_contrasts=CONTRASTS, bootstrap_rule=BOOT_RULE, multiplicity=f"Bonferroni over {N_CONTRASTS} primary contrasts",
               decision_rules=DECISION_RULES, extreme_configs=EXTREME, winsor_configs=WINSOR, random_controls="seed 41973, 3 realizations",
               floors=FLOORS, denominator_fractions=DENOM_FRACS, scales_fwhm_mm=SCALES, boundary_strata=dict(
                   shell="production mask minus 6-neighbour interior (feasibility interior())",
                   distance="scipy distance_transform_edt(mask, sampling=2 mm): Euclidean distance from each mask voxel centre to the nearest non-mask voxel centre",
                   interior_le4mm="interior and distance <= 4 mm", interior_4to6mm="4 < distance <= 6 mm", interior_gt6mm="distance > 6 mm"),
               normalized_disagreement="ND = mean((A-B)^2)/(mean(A^2)+mean(B^2))", gap_direction="Pearson minus Spearman; C1 negative = gap reduced",
               component_reliability="within-participant voxel Spearman between subsets", voxel_bootstrap_replicates=VOX_BOOT,
               implementation_sha256=F.sha(Path(__file__)), compute_stage_sha256=COMPUTE_SHA, feasibility_sha256=F.sha(Path(F.__file__)))
    (dest / "config.json").write_text(json.dumps(F_clean(cfg), indent=2))


def quota():
    try:
        return subprocess.run(["diskusage_report"], capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--resume":
        job = sys.argv[2]
        dest = RESULTS / job
        with gzip.open(dest / "checkpoint.pkl.gz", "rb") as f:
            ck = pickle.load(f)
        out = report(dest, job, ck)
        prior = json.loads((dest / "completion.json").read_text()) if (dest / "completion.json").exists() else {}
        st = dict(status="COMPLETE", compute_status="COMPLETE (checkpoint)", reporting_status="COMPLETE (resumed)", verification="PASS",
                  job_id=job, reporting_job=os.environ.get("HBN_RUN_ID"), resumed_reporting=True, previous_attempt=prior,
                  quota_after=quota(), report_sha256=F.sha(dest / "report.md"), **out)   # [relocation: reporting]
        (dest / "completion.json").write_text(json.dumps(F_clean(st), indent=2))
        return
    job = os.environ["HBN_RUN_ID"]
    require(os.environ.get("EXPERIMENT_NAME") == EXPERIMENT, "Run via the Slurm wrapper")
    dest = RESULTS / job
    q0 = quota()
    try:
        write_config(dest, job)
        ck = compute(dest, job)
        out = report(dest, job, ck)
        st = dict(status="COMPLETE", compute_status="COMPLETE", reporting_status="COMPLETE", verification="PASS", job_id=job, participants=len(ck["results"]),
                  processing_wall_seconds=ck["processing_wall_seconds"], quota_before=q0, quota_after=quota(),
                  report_sha256=F.sha(dest / "report.md"), **out)
        (dest / "completion.json").write_text(json.dumps(F_clean(st), indent=2))
        print(st, flush=True)
    except Exception as e:
        traceback.print_exc()
        (dest / "completion.json").write_text(json.dumps(dict(status="FAIL", compute_status="COMPLETE" if (dest / "checkpoint.pkl.gz").exists() else "FAIL",
                                                              reporting_status="FAIL", error=str(e)[:2000], quota_before=q0)))
        raise


if __name__ == "__main__":
    main()

# EXP=reconfiguration_diagnostics_v01
# STAGE2_RESULT=$ROOT/analysis/multiscale_information_preservation/stage_2_reliability/results/reconfiguration_feasibility_v01/<STAGE2_JOB>
# Reporting-only resume from the compact checkpoint (verifies roster, config and compute-stage checksums):
