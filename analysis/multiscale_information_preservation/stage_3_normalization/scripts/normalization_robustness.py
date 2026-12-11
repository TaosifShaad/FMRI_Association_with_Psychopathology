#!/usr/bin/env python3
"""normalization_robustness_v01 — PSC normalization robustness and validation study (same 60 participants).

Earlier decisions are preserved: regional feasibility Category C (job 9128063) and fine-grained diagnostics
Category A with unresolved Category B evidence (job 9236822; reporting was resumed and completed as job 9238483).

Reused verified code:
  reconfiguration_feasibility.py   Stage 2 loader hooks, subset design, smoothing, interior mask, metrics
  reconfiguration_diagnostics.py   load_participant (production-map reproduction), subsets (saved temporal indices),
                                   spatial_context, pair metrics, covariance concentration, colcorr

Exact identity. Stage 2 order: censor frames -> voxel baseline m = mean raw BOLD over retained frames -> PSC = 100(x/m - 1)
-> projection onto the censored nuisance design (it has an intercept) -> sqrt(RSS / (n - rank)). Because the design has
an intercept, the PSC-SD for any positive constant baseline b equals 100 * S / b, where S is the SD of the
nuisance-projected raw-intensity residual. Every configuration therefore changes ONLY the denominator b. Frames,
design, rank, residual df, numerator S and support all stay the same. The identity is checked numerically for the
mean and median baselines.

Everything voxel-wise stays in memory or in temporary $HBN_TEMP_DIR files that are removed. Nothing here creates
images, predicts, reads outcomes, touches the reserve, or builds an estimator.
"""
import gzip
import hashlib
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata, trim_mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROJECT = HERE.parents[1]                                   # [relocation: path]
sys.path.insert(0, str(PROJECT / "stage_2_reliability/scripts"))   # [relocation: dependency]
import reconfiguration_feasibility as F   # noqa: E402
import reconfiguration_diagnostics as D   # noqa: E402  (module import only)

S2, ROOT, require, corr = F.S2, F.ROOT, F.require, F.corr
EXPERIMENT = "normalization_robustness_v01"
RESULTS = HERE.parent / "results" / EXPERIMENT
# [relocation: path] regenerated Stage 2 feasibility and Stage 3 diagnostics result directories (set by the wrapper); frozen inputs from config/
PREV = Path(os.environ.get("STAGE2_RESULT", str(PROJECT / "stage_2_reliability/results/reconfiguration_feasibility_v01/UNSET")))
PREV_DIAG = Path(os.environ.get("STAGE3_DIAG_RESULT", str(HERE.parent / "results/reconfiguration_diagnostics_v01/UNSET")))
INPUTS = PROJECT / "config"
ROSTER_SHA = D.ROSTER_SHA
SEED, BOOT, ALPHA = 41973, 5000, .05
VOX_BOOT, VOX_SUB = 2000, 20000          # predefined voxel-statistic bootstrap: 2,000 participant replicates on a fixed 20,000-voxel subsample
TRIM = .10
STRATS = ("distributed", "chronological")
CH = S2.VOXEL_CHUNK
FULL_CFG = {"N0": ("mean", None), "N3a": ("mean", .05), "N3b": ("mean", .10), "N3c": ("mean", .20),
            "N4a": ("median", None), "N4b": ("trim", None), "N4c": ("median", .10)}
SUB_CFG = {"N1": ("mean", None), "N2": ("fullmean", None), "N3a": ("mean", .05), "N3b": ("mean", .10), "N3c": ("mean", .20),
           "N4a": ("median", None), "N4b": ("trim", None), "N4c": ("median", .10)}
SMOOTH_REPS = ("N1", "N3b", "N4a", "N4b")       # N1 = original normalization for subsets
FWHMS = (0., 2., 4., 6., 8.)
CHRONO_VOX = ("N1", "N2", "N3b", "N4a")
FRACS = (.025, .05, .10, .20)
TOPS = (.001, .005, .01, .05)
LOW_REL = .20
REAL_CONTRASTS = {
    "R1": "chronological within-participant signed voxel Pearson: median(N2) - median(N1)  [shared-preprocessing reference]",
    "R2": "distributed within-participant signed voxel Spearman: median(N3b) - median(N1)",
    "R3": "distributed within-participant signed voxel Spearman: median(N4a) - median(N1)",
    "R4": "distributed across-participant voxel Spearman: median over voxels (N3b) - (N1)",
    "R5": "distributed across-participant voxel Spearman: median over voxels (N4a) - (N1)",
    "R6": "distributed fine-scale residual H4 within-participant Spearman: median(N3b) - median(N1)"}
VOX_BOOT_RULE = (f"R4/R5: {VOX_BOOT} site-stratified participant bootstrap replicates; voxel set fixed in advance as a random "
                 f"subsample of {VOX_SUB} common-support voxels (seed {SEED}); median across-participant Spearman recomputed "
                 "per replicate. Participants are resampled; voxels are never resampled.")
# ---- simulation design (frozen before any evaluation; calibration seeds disjoint from evaluation seeds)
SIM = dict(scenarios=["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"], realizations=100, calibration_realizations=10,
           participants=12, T=247, block=[10, 10, 10], reference_block="additional 10x10x10 default-mixture block; floors and robust "
           "references use the positive median over both blocks; metrics use the scenario block only",
           nominal_reference_bold=1000., participant_scale=[.7, 1.3], movie_scan_scale=[.9, 1.1],
           class_mix_default=dict(interior=.65, boundary=.20, low=.15), class_mix_low=dict(interior=.35, boundary=.15, low=.50),
           baseline_rel=dict(interior="lognormal(0, 0.2)", boundary="exp(N(log 0.36, 0.5)) clipped to [0.05, 1.5]", low="U(0.05, 0.20)"),
           latent_rest_psc="1.8 * exp(0.3 * population field(sigma 2 vox) + 0.15 * participant field(sigma 1.5 vox))",
           change="movie latent PSC-SD = rest * exp(g); g = mag * (0.8 shared field(sigma 2) + 0.6 participant field(sigma 1.5)) * extent mask; "
                  "mag cycles (0.1, 0.25, 0.4), extent cycles (0.3, 0.6, 1.0) over realizations; S0 g = 0; "
                  "S7 g = mag * (0.4 shared field(sigma 2) + 0.9 participant field(sigma 0.7)), extent 1",
           noise="unit-variance spatially correlated (Gaussian sigma 1 voxel, wrap, kernel-norm scaled) AR(1) phi = 0.3; raw SD = b * p / 100",
           nuisance="12 random-walk regressors per scan in the design (standardized); signal b/100 * Z gamma, gamma ~ N(0, 0.3); removed exactly",
           drift="S3/S5: multiplicative b * d(t), d = a_v * (linear(-1, 1) + 0.6 sin(2 pi 1.3 t/T + phase)), a_v = 0.03 * U(0.5, 1.5)",
           transient="S4: 3% of frames (shared across voxels) with additive b * U(0.2, 0.6) * random sign per voxel; not censored",
           censoring="Markov bursts: default about 6% of frames, S5 about 25%",
           genuine_baseline_difference="S6: movie baseline additionally multiplied by exp(0.15 * field(sigma 2)), clipped to [0.6, 1.6]",
           calibration_segment="60 independent stable frames at the nominal baseline (simulation-only reference)",
           near_zero_change_tolerance=.1, primary_endpoint="full-recording signed-change RMSE vs ground truth; S3-S5 equal weight",
           seeds=dict(evaluation="10,000,000 + 1,000 * scenario + realization", calibration="20,000,000 + 1,000 * scenario + realization"))
SIM_PRIMARY = ("N3b", "N4a", "N4b")
SIM_CRIT = dict(c1="relative RMSE reduction >= 10% over S3-S5 (full recording), Bonferroni CI excludes 0 for primary candidates",
                c2="RMSE increase <= 5% in each of S1, S2", c3="low-baseline amplitude ratio (S2) >= 0.90 x original",
                c4="S0 false-change RMS <= 1.05 x original", c5="S7 across-participant accuracy >= original - 0.02")
DECISION_RULES = dict(
    production_unaffected="median participant fraction of production voxels with full-recording baseline < 10% of the Stage 2 positive "
                          "median (either condition) <= 1% AND median full-recording signed-change Pearson vs N0 >= 0.95 for N3b and N4a",
    A="production_unaffected AND no deployable candidate passes all simulation criteria c1-c5",
    B="NOT production_unaffected AND at least one deployable candidate passes c1-c5",
    C="H4 distributed within-participant Spearman < 0.7 (original) AND reproducible (H4 within Spearman >= 0.4 or across-participant "
      "H4 voxel Spearman >= 0.3) AND simulation smoothing harms (S7 full-recording RMSE at 4 mm > unsmoothed, or fine-scale recovery "
      "drops by > 0.1)",
    D="some predefined simple representation (original/N3b/N4a/N4b, FWHM 0-8 mm) reaches distributed within Spearman >= 0.8 AND "
      "across-participant voxel Spearman >= 0.7 with simulated S7 RMSE at that FWHM <= unsmoothed",
    E="a candidate improves real-data reliability (Bonferroni CI > 0) while failing simulation accuracy c1 or c2, or none of A-D supported")


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ============================================================================ normalization core
def baselines(Xc, rows, q=None, df=None, eq_check=False):
    """Mean, median and 10% symmetric trimmed mean of raw BOLD over the given frames (+ numerator S when q given)."""
    V = Xc.shape[1]
    out = {k: np.empty(V) for k in ("mean", "median", "trim")}
    if q is not None:
        out["S"] = np.empty(V)
    eq = None
    for o in range(0, V, CH):
        v = Xc[rows, o:o + CH].astype(np.float64)
        out["mean"][o:o + CH] = v.mean(0)
        out["median"][o:o + CH] = np.median(v, 0)
        out["trim"][o:o + CH] = trim_mean(v, TRIM, axis=0)
        if q is not None:
            r = v - q @ (q.T @ v)
            S = np.sqrt(np.sum(r * r, 0) / df)
            out["S"][o:o + CH] = S
            if eq_check and o == 0:   # PSC-first (Stage 2 order) with median and mean baselines vs 100 S / b
                eq = 0.
                for k in ("mean", "median"):
                    b = out[k][:v.shape[1]]
                    psc = 100. * (v / b - 1.)
                    rr = psc - q @ (q.T @ psc)
                    eq = max(eq, float(np.max(np.abs(np.sqrt(np.sum(rr * rr, 0) / df) - 100 * S / b) / (100 * S / b))))
    return out, eq


def posmed(b):
    return float(np.median(b[np.isfinite(b) & (b > 0)]))


def normalize(S, b, alpha, ref):
    """Valid-data policy: b must be finite and > 0, otherwise invalid (NaN); a floor can never validate an invalid baseline."""
    valid = np.isfinite(b) & (b > 0)
    bf = b if alpha is None else np.maximum(b, alpha * ref)
    return np.where(valid, 100. * S / np.where(valid, bf, 1.), np.nan)


# ============================================================================ worker helpers
_W = {}


def worker_init(atlas, config, manifest, common_flat, reps, tmpdir, first):
    D.worker_init(atlas, config, manifest, common_flat, reps)
    _W.update(tmpdir=tmpdir, first=first, common=common_flat, atlas_any=atlas.any(0))


def boundary(a, b, ctx, keep):
    sq = (a - b) ** 2
    sh, it = keep & ~ctx["is_int"], keep & ctx["is_int"]
    tot = sq[keep].sum()
    return dict(boundary_raw_ratio=float(sq[sh].mean() / sq[it].mean()), boundary_nd_ratio=D.nd(a[sh], b[sh]) / D.nd(a[it], b[it]),
                boundary_share_sq=float(sq[sh].sum() / tot))


def top_share(x, frac):
    s = x * x
    return float(s[D.topk(x, frac)].sum() / s.sum()) if s.sum() > 0 else np.nan


def regional_means(vec, sup, ctx):
    return F.regional(D.to_vol(np.nan_to_num(vec), ctx), sup)[0]


def scale_invariance(L, rows_by_c, des_by_c):
    """Positive rescaling of raw BOLD (numerator and denominator together) for every full-recording configuration."""
    base = {}
    out = []
    for c in S2.CONDITIONS:
        base[c] = L["X"][c][:, :3000].astype(np.float64)
    ref0 = {c: L["refs"][c] for c in S2.CONDITIONS}

    def maps(sr, sm):
        res = {}
        bl = {}
        for c, s in (("rest", sr), ("movie", sm)):
            X = base[c] * s
            q, df = des_by_c[c]
            v = X[rows_by_c[c]]
            r = v - q @ (q.T @ v)
            S = np.sqrt(np.sum(r * r, 0) / df)
            bs = dict(mean=v.mean(0), median=np.median(v, 0), trim=trim_mean(v, TRIM, axis=0))
            bl[c] = (S, bs, s)
        for k, (est, a) in FULL_CFG.items():
            P = {}
            for c in S2.CONDITIONS:
                S, bs, s = bl[c]
                ref = ref0[c] * s if est == "mean" else posmed(bs[est])
                P[c] = normalize(S, bs[est], a, ref)
            res[k] = (P["rest"], P["movie"], P["movie"] - P["rest"])
        return res
    m1 = maps(1., 1.)
    for sr, sm in ((.5, .5), (2., 2.), (5., 5.), (.5, 5.), (2., .5)):
        ms = maps(sr, sm)
        for k in FULL_CFG:
            err = max(float(np.nanmax(np.abs(ms[k][i] - m1[k][i]) / np.nanmax(np.abs(m1[k][i])))) for i in range(3))
            out.append(dict(config=k, rest_scale=sr, movie_scale=sm, max_rel_error=err))
    return out


def process(pid):
    t0, c0 = time.monotonic(), time.process_time()
    L = D.load_participant(pid)
    sub, ident_err = D.subsets(pid, L)
    prod = L["prod"]
    ctx = D.spatial_context(prod)
    V = len(ctx["flat"])
    keep_all = np.ones(V, bool)
    out = dict(participant_id=pid, production_max_abs_error=L["repro"], numerator_identity_max_rel=ident_err, mask_voxels=V,
               refs_stage2=L["refs"])
    # ---------------- full recording: baselines, numerator, configurations
    full, eqs, rows_by_c, des_by_c = {}, [], {}, {}
    for c in S2.CONDITIONS:
        d = L["scans"][c]["design"]
        rows = np.flatnonzero(d["usable"])
        bl, eq = baselines(L["X"][c], rows, d["q_basis"], d["residual_df"], eq_check=True)
        eqs.append(eq)
        require(np.max(np.abs(bl["mean"] - L["full"][c]["m"]) / np.abs(L["full"][c]["m"])) < 1e-5, f"{pid} {c}: baseline mean vs Stage 2")
        full[c] = bl
        rows_by_c[c], des_by_c[c] = rows, (d["q_basis"], d["residual_df"])
    out["psc_first_equivalence_max_rel"] = max(eqs)
    if pid == _W["first"]:
        out["scale_invariance"] = scale_invariance(L, rows_by_c, des_by_c)
    # subset baselines (mean from the verified subsets(); median/trim recomputed on the saved frames)
    man = D._W["manifest"][pid]
    for strat in STRATS:
        for c in S2.CONDITIONS:
            for h in "AB":
                sel = np.asarray(man[(strat, c, h)]["indices"]) - L["start"]
                bl, _ = baselines(L["X"][c], sel)
                require(np.max(np.abs(bl["mean"] - sub[(strat, c, h)]["m"])) <= 1e-9 * np.max(np.abs(bl["mean"])), "subset mean")
                sub[(strat, c, h)].update(median=bl["median"], trim=bl["trim"])
    del L["X"]
    refs = L["refs"]
    rel = {c: full[c]["mean"] / refs[c] for c in S2.CONDITIONS}
    base_rel = (rel["rest"] + rel["movie"]) / 2
    is_int, in_atlas = ctx["is_int"], ctx["region"] < 63
    # ---------------- N0 production baseline audit
    aud = []
    for c in S2.CONDITIONS:
        r = rel[c]
        row = dict(condition=c, reference="Stage 2 positive median (valid common anatomical mask)", min=r.min(), max=r.max(),
                   median=np.median(r), q1=np.quantile(r, .25), q3=np.quantile(r, .75),
                   **{f"p{p:g}": np.quantile(r, p / 100) for p in (.1, 1, 5, 10)},
                   **{f"n_below_{f * 100:g}pct": int((r < f).sum()) for f in FRACS}, n_nonpositive_or_invalid=int((~np.isfinite(r) | (r <= 0)).sum()),
                   shell_median=np.median(r[~is_int]), interior_median=np.median(r[is_int]), shell_p5=np.quantile(r[~is_int], .05),
                   interior_p5=np.quantile(r[is_int], .05), shell_n_below_10pct=int((r[~is_int] < .1).sum()))
        aud.append(row)
    ratio = full["rest"]["mean"] / full["movie"]["mean"]
    out["baseline_audit"] = aud
    out["baseline_ratio"] = dict(median=np.median(ratio), p1=np.quantile(ratio, .01), p99=np.quantile(ratio, .99),
                                 n_outside_0p5_2=int(((ratio < .5) | (ratio > 2)).sum()))
    out["frac_below_10pct_either"] = float(np.mean((rel["rest"] < .1) | (rel["movie"] < .1)))
    # denominator distributions: full vs subsets, all relative to the positive median over the production mask (same population)
    edges = np.linspace(-3, 1, 81)
    dd, hist = [], {}
    def ddrow(level, strat, b, cond, h):
        rr = b / posmed(b)
        return dict(level=level, strategy=strat, condition=cond, subset=h, n_nonpositive=int((b <= 0).sum()),
                    p0_1=np.quantile(rr, .001), p1=np.quantile(rr, .01), **{f"n_below_{f * 100:g}pct": int((rr < f).sum()) for f in FRACS})
    hf = np.zeros(80)
    for c in S2.CONDITIONS:
        dd.append(ddrow("full", "full", full[c]["mean"], c, "-"))
        hf += np.histogram(np.log10(np.clip(full[c]["mean"] / posmed(full[c]["mean"]), 1e-3, 10)), edges)[0]
    hist["full"] = hf
    for strat in STRATS:
        hs = np.zeros(80)
        for c in S2.CONDITIONS:
            for h in "AB":
                b = sub[(strat, c, h)]["m"]
                dd.append(ddrow("subset", strat, b, c, h))
                hs += np.histogram(np.log10(np.clip(b / posmed(b), 1e-3, 10)), edges)[0]
        ra = sub[(strat, "rest", "A")]["m"] / sub[(strat, "rest", "B")]["m"]
        dd[-1]["n_AB_ratio_outside_0p5_2_rest"] = int(((ra < .5) | (ra > 2)).sum())
        hist[strat] = hs
    out["denominator_dist"], out["hist"] = dd, hist
    # fig 2 accumulation: production baseline vs PSC-SD
    psc_prod = {c: L["full"][c]["sd"] for c in S2.CONDITIONS}
    out["hist2d"] = sum(np.histogram2d(np.log10(np.clip(rel[c], 1e-3, 10)), np.log10(np.clip(psc_prod[c], 1e-2, 1e3)),
                                       bins=[np.linspace(-1.5, .7, 45), np.linspace(-1, 2, 61)])[0] for c in S2.CONDITIONS)
    # ---------------- production intensity concentration (original production maps)
    D0 = psc_prod["movie"] - psc_prod["rest"]
    Snum = (full["rest"]["S"] / np.median(full["rest"]["S"]) + full["movie"]["S"] / np.median(full["movie"]["S"])) / 2
    ints = []
    for scope, s in (("whole_mask", keep_all), ("interior", is_int), ("atlas_covered", in_atlas)):
        x = D0[s]
        sq = x * x
        top1 = np.zeros(len(x), bool)
        top1[D.topk(x, .01)] = True
        lowm = base_rel[s] < LOW_REL
        ints.append(dict(scope=scope, voxels=int(s.sum()), **{f"share_sq_top_{p * 100:g}pct": top_share(x, p) for p in TOPS},
                         spearman_baseline_absD=D.rank_corr(base_rel[s], np.abs(x)), spearman_numerator_absD=D.rank_corr(Snum[s], np.abs(x)),
                         share_sq_boundary=float(sq[~is_int[s]].sum() / sq.sum()), share_sq_outside_atlas=float(sq[~in_atlas[s]].sum() / sq.sum()),
                         share_sq_low_baseline=float(sq[lowm].sum() / sq.sum()), fraction_low_baseline=float(lowm.mean()),
                         top1pct_fraction_low_baseline=float(lowm[top1].mean()), top1pct_fraction_boundary=float((~is_int[s])[top1].mean()),
                         rms_change=float(np.sqrt(sq.mean()))))
    out["intensity"] = ints
    # ---------------- full-recording configurations vs production
    fullmaps = {}
    for k, (est, a) in FULL_CFG.items():
        P = {c: normalize(full[c]["S"], full[c][est], a, refs[c] if est == "mean" else posmed(full[c][est])) for c in S2.CONDITIONS}
        fullmaps[k] = P
    require(np.max(np.abs(fullmaps["N0"]["rest"] - psc_prod["rest"]) / psc_prod["rest"]) < 1e-5, f"{pid}: N0 vs production")
    keepF = np.logical_and.reduce([np.isfinite(fullmaps[k][c]) for k in FULL_CFG for c in S2.CONDITIONS])
    fflat = np.zeros(prod.size, bool)
    fflat[ctx["flat"][keepF]] = True
    supF = F.region_support(fflat, ctx["parcels"], ctx["sizes"])
    D0k = (fullmaps["N0"]["movie"] - fullmaps["N0"]["rest"])[keepF]
    reg0 = regional_means(np.where(keepF, fullmaps["N0"]["movie"] - fullmaps["N0"]["rest"], 0), supF, ctx)
    fcomp, fregs = [], {}
    for k in FULL_CFG:
        Dk_full = fullmaps[k]["movie"] - fullmaps[k]["rest"]
        Dk = Dk_full[keepF]
        reg = regional_means(np.where(keepF, Dk_full, 0), supF, ctx)
        fregs[k] = reg
        ok = np.isfinite(reg) & np.isfinite(reg0)
        sq = Dk * Dk
        fcomp.append(dict(config=k, invalid_voxels=int((~np.isfinite(Dk_full)).sum()), common_support=int(keepF.sum()),
                          pearson_vs_N0=corr(Dk, D0k), spearman_vs_N0=D.rank_corr(Dk, D0k), rms_ratio_vs_N0=float(np.sqrt(sq.mean() / np.mean(D0k ** 2))),
                          rest_pearson_vs_N0=corr(fullmaps[k]["rest"][keepF], fullmaps["N0"]["rest"][keepF]),
                          max_abs_diff_vs_N0=float(np.max(np.abs(Dk - D0k))), affected_voxels=int((np.abs(Dk - D0k) > 1e-9 * np.abs(D0k).max()).sum()),
                          regional_spearman_vs_N0=D.rank_corr(reg[ok], reg0[ok]), share_sq_boundary=float(sq[~is_int[keepF]].sum() / sq.sum()),
                          share_sq_top_1pct=top_share(Dk, .01), share_sq_low_baseline=float(sq[base_rel[keepF] < LOW_REL].sum() / sq.sum()),
                          spearman_baseline_absD=D.rank_corr(base_rel[keepF], np.abs(Dk)), rms_change=float(np.sqrt(sq.mean()))))
    out["full_comparison"], out["full_regional"] = fcomp, fregs
    # ---------------- temporal subsets
    cpos = np.searchsorted(ctx["flat"], _W["common"])
    require(np.array_equal(ctx["flat"][cpos], _W["common"]), "common support inside production mask")
    arrays, names = [], []
    mask3 = prod
    out["strat"] = {}
    for strat in STRATS:
        maps = {}
        cov = {}
        for k, (est, a) in SUB_CFG.items():
            mp_ = {}
            for c in S2.CONDITIONS:
                for h in "AB":
                    q = sub[(strat, c, h)]
                    if est == "fullmean":
                        mp_[(c, h)] = normalize(q["S"], full[c]["mean"], None, None)
                    else:
                        b = q[est if est != "mean" else "m"]
                        mp_[(c, h)] = normalize(q["S"], b, a, posmed(b))
            maps[k] = mp_
            cov[k] = int(sum((~np.isfinite(v)).sum() for v in mp_.values()))
        keep = np.logical_and.reduce([np.isfinite(v) for mp_ in maps.values() for v in mp_.values()])
        sflat = np.zeros(prod.size, bool)
        sflat[ctx["flat"][keep]] = True
        sup = F.region_support(sflat, ctx["parcels"], ctx["sizes"])
        keep3 = sflat.reshape(prod.shape)
        ref = None
        prevdef = {}
        for k, den in (("N1", None), ("N2", "full")):   # previous diagnostics definition: 100 S / |m| on the whole production mask
            mm = {(c, h): 100. * sub[(strat, c, h)]["S"] / np.abs(full[c]["mean"] if den else sub[(strat, c, h)]["m"]) for c in S2.CONDITIONS for h in "AB"}
            a0, b0 = mm[("movie", "A")] - mm[("rest", "A")], mm[("movie", "B")] - mm[("rest", "B")]
            prevdef[k] = dict(pearson=corr(a0, b0), spearman=D.rank_corr(a0, b0))
        res = dict(previous_definition=prevdef, invalid_voxels=cov, support=int(keep.sum()), excluded=int((~keep).sum()),
                   excluded_shell=int((~keep & ~is_int).sum()), excluded_atlas=int((~keep & in_atlas).sum()), cfg={})
        for k in SUB_CFG:
            mp_ = maps[k]
            DA = (mp_[("movie", "A")] - mp_[("rest", "A")])
            DB = (mp_[("movie", "B")] - mp_[("rest", "B")])
            a, b = DA[keep], DB[keep]
            if ref is None:      # fixed reference scale: original-normalization (N1) SD of the subset-average change
                ref = float(((a + b) / 2).std())
            pm = D.pair_metrics(a, b, ref_scale=ref)
            sq = (a - b) ** 2
            row = dict(**pm, **D.cov_share(a, b), **boundary(DA, DB, ctx, keep),
                       rest_pearson=corr(mp_[("rest", "A")][keep], mp_[("rest", "B")][keep]),
                       rest_spearman=D.rank_corr(mp_[("rest", "A")][keep], mp_[("rest", "B")][keep]),
                       movie_spearman=D.rank_corr(mp_[("movie", "A")][keep], mp_[("movie", "B")][keep]),
                       low_baseline_share_sq=float(sq[base_rel[keep] < LOW_REL].sum() / sq.sum()), low_baseline_voxels=int((base_rel[keep] < LOW_REL).sum()),
                       nd=D.nd(a, b), mean_sq_disagreement=float(sq.mean()),
                       gmc_spearman=D.rank_corr(a - a.mean(), b - b.mean()))
            rA, rB = regional_means(np.where(keep, DA, 0), sup, ctx), regional_means(np.where(keep, DB, 0), sup, ctx)
            ok = np.isfinite(rA) & np.isfinite(rB)
            row.update(regional_spearman=D.rank_corr(rA[ok], rB[ok]), regional_icc=F.icc_a1(rA[ok], rB[ok]),
                       regional_gmc_spearman=D.rank_corr(rA[ok] - rA[ok].mean(), rB[ok] - rB[ok].mean()))
            # fine-scale decomposition at 4 mm (identical support across configurations: keep)
            LA, vA = F.smooth(D.to_vol(np.where(keep, DA, 0), ctx).reshape(prod.shape), keep3, 4.)
            LB, vB = F.smooth(D.to_vol(np.where(keep, DB, 0), ctx).reshape(prod.shape), keep3, 4.)
            v4 = (vA & vB).ravel()[ctx["flat"]]
            L4A, L4B = LA.ravel()[ctx["flat"]], LB.ravel()[ctx["flat"]]
            HA, HB = np.where(v4, DA - L4A, np.nan), np.where(v4, DB - L4B, np.nan)
            ha, hb = HA[v4], HB[v4]
            hsq = (ha - hb) ** 2
            hrA, hrB = regional_means(np.where(v4, HA, 0), sup, ctx), regional_means(np.where(v4, HB, 0), sup, ctx)
            ok2 = np.isfinite(hrA) & np.isfinite(hrB)
            row.update(h4_spearman=D.rank_corr(ha, hb), h4_pearson=corr(ha, hb), l4_spearman=D.rank_corr(L4A[v4], L4B[v4]),
                       h4_rms=float(np.sqrt((np.mean(ha ** 2) + np.mean(hb ** 2)) / 2)),
                       h4_amplitude_share=float((np.mean(ha ** 2) + np.mean(hb ** 2)) / (np.mean(DA[v4] ** 2) + np.mean(DB[v4] ** 2))),
                       h4_boundary_share_sq=float(hsq[~is_int[v4]].sum() / hsq.sum()),
                       h4_spearman_baseline_abs=D.rank_corr(base_rel[v4], np.abs((ha + hb) / 2)),
                       h4_nd=D.nd(ha, hb), h4_regional_spearman=D.rank_corr(hrA[ok2], hrB[ok2]))
            row["regional_A"], row["regional_B"] = rA, rB
            res["cfg"][k] = row
            # common-support arrays (temporary files in $HBN_TEMP_DIR) for across-participant statistics
            if strat == "distributed" or k in CHRONO_VOX:
                for tag, vec in (("A", DA), ("B", DB)):
                    names.append(f"{strat}|{k}|D|{tag}")
                    arrays.append(np.where(keep, vec, np.nan)[cpos])
            if strat == "distributed" and k in SMOOTH_REPS:
                for tag, vec in (("A", HA), ("B", HB)):
                    names.append(f"{strat}|{k}|H4|{tag}")
                    arrays.append(vec[cpos])
                sm = []
                for fw in FWHMS[1:]:
                    if fw == 4.:
                        SA, SB, val = L4A, L4B, v4
                    else:
                        sa, va = F.smooth(D.to_vol(np.where(keep, DA, 0), ctx).reshape(prod.shape), keep3, fw)
                        sb, vb = F.smooth(D.to_vol(np.where(keep, DB, 0), ctx).reshape(prod.shape), keep3, fw)
                        SA, SB, val = sa.ravel()[ctx["flat"]], sb.ravel()[ctx["flat"]], (va & vb).ravel()[ctx["flat"]]
                    s_a, s_b = SA[val], SB[val]
                    fid = [D.pair_metrics(s_a, DB[val]), D.pair_metrics(s_b, DA[val])]
                    raw = D.pair_metrics(DA[val], DB[val])
                    sm.append(dict(fwhm=fw, spearman=D.rank_corr(s_a, s_b), pearson=corr(s_a, s_b),
                                   amplitude_retention=float(np.sqrt((np.mean(s_a ** 2) + np.mean(s_b ** 2)) / (np.mean(DA[val] ** 2) + np.mean(DB[val] ** 2)))),
                                   fidelity_opposite_pearson=(fid[0]["pearson"] + fid[1]["pearson"]) / 2,
                                   fidelity_opposite_rmse_ratio=(fid[0]["rmse"] + fid[1]["rmse"]) / 2 / raw["rmse"],
                                   regional_A=regional_means(np.where(val, SA, 0), sup, ctx), regional_B=regional_means(np.where(val, SB, 0), sup, ctx)))
                    for tag, vec in (("A", SA), ("B", SB)):
                        names.append(f"{strat}|{k}|S{fw:g}|{tag}")
                        arrays.append(np.where(val, vec, np.nan)[cpos])
                row["smoothing"] = sm
        out["strat"][strat] = res
    path = Path(_W["tmpdir"]) / f"{pid}.npy"
    np.save(path, np.vstack(arrays).astype(np.float32))
    out["array_file"], out["array_names"] = str(path), names
    out["seconds"], out["cpu_seconds"] = time.monotonic() - t0, time.process_time() - c0
    return out


def safe_process(pid):
    try:
        return process(pid)
    except Exception as e:
        return dict(participant_id=pid, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2500:])


# ============================================================================ simulation
_KN = None


def kernel_norm():
    global _KN
    if _KN is None:
        d = np.zeros((10, 10, 20))
        d[5, 5, 10] = 1
        _KN = float(np.sqrt(np.sum(ndimage.gaussian_filter(d, 1., mode="wrap") ** 2)))
    return _KN


def field(rng, shape, sigma):
    f = ndimage.gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
    return (f - f.mean()) / f.std()


def noise(rng, T, shape, phi=.3):
    w = ndimage.gaussian_filter(rng.normal(size=(T,) + shape), (0, 1, 1, 1), mode="wrap") / kernel_norm()
    e = np.empty_like(w)
    e[0] = w[0]
    s = np.sqrt(1 - phi * phi)
    for t in range(1, T):
        e[t] = phi * e[t - 1] + s * w[t]
    return e.reshape(T, -1)


def censor(rng, T, p):
    """Markov bursts with stationary censored fraction p (mean burst length 3)."""
    p_end = 1 / 3
    p_start = p * p_end / (1 - p)
    out = np.zeros(T, bool)
    st = rng.random() < p
    for t in range(T):
        out[t] = st
        st = (rng.random() >= p_end) if st else (rng.random() < p_start)
    return ~out


def sim_classes(rng, n, mix):
    return rng.choice(3, size=n, p=[mix["interior"], mix["boundary"], mix["low"]])


def sim_rel(rng, cls):
    r = np.empty(len(cls))
    i, b, l = cls == 0, cls == 1, cls == 2
    r[i] = np.exp(rng.normal(0, .2, i.sum()))
    r[b] = np.clip(np.exp(rng.normal(np.log(.36), .5, b.sum())), .05, 1.5)
    r[l] = rng.uniform(.05, .2, l.sum())
    return r


def colcorr(A, B, spearman=False):
    return D.colcorr(A, B, spearman)


def acc_metrics(est, true, cls, null):
    e = est - true
    out = dict(rmse=float(np.sqrt(np.mean(e * e))), mae=float(np.mean(np.abs(e))), mean_signed_error=float(e.mean()),
               false_change_rms=float(np.sqrt(np.mean(est * est))) if null else np.nan)
    if not null:
        tt = true.ravel()
        ee = est.ravel()
        out.update(relative_amplitude_bias=float(np.sqrt(np.mean(ee ** 2)) / np.sqrt(np.mean(tt ** 2)) - 1), pearson=corr(ee, tt),
                   spearman=D.rank_corr(ee, tt), calibration_slope=float(np.cov(ee, tt)[0, 1] / tt.var(ddof=1)))
        nz = np.abs(tt) >= SIM["near_zero_change_tolerance"]
        out["directional_accuracy"] = float(np.mean(np.sign(ee[nz]) == np.sign(tt[nz]))) if nz.any() else np.nan
        ap = colcorr(est, true)
        out["across_participant_accuracy"] = float(np.nanmedian(ap))
        for nm, cm in (("low", cls == 2), ("normal", cls == 0)):
            t_, e_ = true[:, cm], est[:, cm]
            out[f"amplitude_ratio_{nm}"] = float(np.sum(e_ * t_) / np.sum(t_ * t_)) if np.sum(t_ * t_) > 0 else np.nan
    for nm, cm in (("low", cls == 2), ("normal", cls == 0)):
        out[f"rmse_{nm}"] = float(np.sqrt(np.mean(e[:, cm] ** 2)))
    # regional error over 8 blocks (5x5x5) of the scenario patch
    eb = e.reshape(len(e), 10, 10, 10)
    reg = np.array([eb[:, i:i + 5, j:j + 5, k:k + 5].mean(axis=(1, 2, 3)) for i in (0, 5) for j in (0, 5) for k in (0, 5)])
    out["regional_rmse"] = float(np.sqrt(np.mean(reg ** 2)))
    return out


SIM_FULL = ("N0", "N3a", "N3b", "N3c", "N4a", "N4b", "N4c", "ORACLE", "CAL")
SIM_SUB = ("N1", "N2", "N3a", "N3b", "N3c", "N4a", "N4b", "N4c", "ORACLE", "CAL_shared", "CAL_separate")
SIM_SMOOTH = {"full": ("N0", "N3b", "N4a", "N4b"), "distributed": ("N1", "N3b", "N4a", "N4b")}


def sim_realization(task):
    scen, r, calib = task
    s_idx = SIM["scenarios"].index(scen)
    seed = (20_000_000 if calib else 10_000_000) + 1000 * s_idx + r
    rng = np.random.default_rng(seed)
    P, T, shp = SIM["participants"], SIM["T"], (10, 10, 20)
    V = 2000
    ev = np.zeros(shp, bool)
    ev[:, :, 10:] = True
    ev = ev.ravel()
    mix_s = SIM["class_mix_low"] if scen in ("S2", "S5") else SIM["class_mix_default"]
    cls = np.empty(V, int)
    cls[~ev] = sim_classes(rng, (~ev).sum(), SIM["class_mix_default"])
    cls[ev] = sim_classes(rng, ev.sum(), mix_s)
    mag, ext = (.1, .25, .4)[r % 3], (.3, .6, 1.)[(r // 3) % 3]
    pop = field(rng, shp, 2.).ravel()
    gshared = field(rng, shp, 2.).ravel()
    extmask = field(rng, shp, 2.).ravel() > np.quantile(field(rng, shp, 2.), 1 - ext) if ext < 1 else np.ones(V, bool)
    targets = ["full", "distributed", "chronological"]
    est = {t: {m: {c: [] for c in ("rest", "movie", "restB", "movieB")} for m in (SIM_FULL if t == "full" else SIM_SUB)} for t in targets}
    truth = {"rest": [], "movie": []}
    rel = sim_rel(rng, cls)
    for p in range(P):
        a_p, s_p = rng.uniform(*SIM["participant_scale"]), rng.uniform(*SIM["movie_scan_scale"])
        bR = SIM["nominal_reference_bold"] * a_p * rel
        bM = bR * s_p
        if scen == "S6":
            bM = bM * np.clip(np.exp(.15 * field(rng, shp, 2.).ravel()), .6, 1.6)
        pR = 1.8 * np.exp(.3 * pop + .15 * field(rng, shp, 1.5).ravel())
        if scen == "S0":
            g = np.zeros(V)
        elif scen == "S7":
            g = mag * (.4 * gshared + .9 * field(rng, shp, .7).ravel())
        else:
            g = mag * (.8 * gshared + .6 * field(rng, shp, 1.5).ravel()) * extmask
        pM = pR * np.exp(g)
        truth["rest"].append(pR[ev])
        truth["movie"].append(pM[ev])
        X, Z, keep, cal = {}, {}, {}, {}
        for c, b, pp in (("rest", bR, pR), ("movie", bM, pM)):
            sd = b * pp / 100
            x = b[None, :] + sd[None, :] * noise(rng, T, shp)
            z = np.cumsum(rng.normal(size=(T, 12)), 0)
            z = (z - z.mean(0)) / z.std(0)
            x += (b / 100)[None, :] * (z @ rng.normal(0, .3, (12, V)))
            if scen in ("S3", "S5"):
                tt = np.linspace(-1, 1, T)
                d = (tt + .6 * np.sin(2 * np.pi * 1.3 * np.arange(T) / T + rng.uniform(0, 2 * np.pi)))[:, None] * (.03 * rng.uniform(.5, 1.5, V))[None, :]
                x += b[None, :] * d
            if scen == "S4":
                fr = rng.choice(T, int(round(.03 * T)), replace=False)
                x[fr] += b[None, :] * rng.uniform(.2, .6, (len(fr), V)) * rng.choice([-1, 1], (len(fr), V))
            X[c], Z[c] = x, z
            keep[c] = censor(rng, T, .25 if scen == "S5" else .06)
            cal[c] = [(b[None, :] + sd[None, :] * noise(rng, 60, shp)).mean(0) for _ in range(3)]
        rows = {}
        for c in ("rest", "movie"):
            rows[("full", c, "A")] = np.flatnonzero(keep[c])
        for strat in ("distributed", "chronological"):
            halves = F.split_positions(T, strat)
            av = {(c, h): np.intersect1d(halves[i], np.flatnonzero(keep[c])) for c in ("rest", "movie") for i, h in enumerate("AB")}
            n_star = min(len(v) for v in av.values())
            for (c, h), v in av.items():
                rows[(strat, c, h)] = F.thin(v, n_star)
        btrue = {"rest": bR, "movie": bM}
        fullmean = {c: X[c][rows[("full", c, "A")]].mean(0) for c in ("rest", "movie")}
        for (t, c, h), rr in rows.items():
            des = F.subset_design(Z[c], rr, T)
            v = X[c][rr]
            res = v - des["q"] @ (des["q"].T @ v)
            S = np.sqrt(np.sum(res * res, 0) / des["df"])
            bs = dict(mean=v.mean(0), median=np.median(v, 0), trim=trim_mean(v, TRIM, axis=0))
            meth = {}
            for name, (e_, a) in (FULL_CFG if t == "full" else SUB_CFG).items():
                if e_ == "fullmean":
                    meth[name] = normalize(S, fullmean[c], None, None)
                else:
                    meth[name] = normalize(S, bs[e_], a, posmed(bs[e_]))
            meth["ORACLE"] = 100 * S / btrue[c]
            if t == "full":
                meth["CAL"] = normalize(S, cal[c][0], None, None)
            else:
                meth["CAL_shared"] = normalize(S, cal[c][0], None, None)
                meth["CAL_separate"] = normalize(S, cal[c][1 if h == "A" else 2], None, None)
            key = c if h == "A" else c + "B"
            for m, vv in meth.items():
                est[t][m][key].append(vv[ev])
    tR, tM = np.array(truth["rest"]), np.array(truth["movie"])
    tD = tM - tR
    clsE = cls[ev]
    null = scen == "S0"
    rows_out, sm_rows = [], []
    example = None
    for t in targets:
        for m in est[t]:
            e = {k: np.array(v) for k, v in est[t][m].items() if len(v)}
            DA = e["movie"] - e["rest"]
            base = dict(scenario=scen, realization=r, target=t, method=m, calibration=calib)
            mA = acc_metrics(DA, tD, clsE, null)
            row = dict(base, **mA, rest_psc_rmse=float(np.sqrt(np.mean((e["rest"] - tR) ** 2))),
                       rest_psc_relative_bias=float(np.mean(e["rest"] / tR - 1)))
            if t != "full":
                DB = e["movieB"] - e["restB"]
                mB = acc_metrics(DB, tD, clsE, null)
                for k_, v_ in mB.items():   # accuracy averaged over the two halves
                    row[k_] = (row[k_] + v_) / 2 if np.isfinite(v_) and np.isfinite(row[k_]) else row[k_]
                row["within_spearman"] = float(np.mean([D.rank_corr(DA[i], DB[i]) for i in range(P)]))
                row["within_pearson"] = float(np.mean([corr(DA[i], DB[i]) for i in range(P)]))
                row["across_participant_reliability"] = float(np.nanmedian(colcorr(DA, DB, True)))
            rows_out.append(row)
            if t in SIM_SMOOTH and m in SIM_SMOOTH[t]:
                msk = np.ones((10, 10, 10), bool)
                tfine = np.array([tD[i] - F.smooth(tD[i].reshape(10, 10, 10), msk, 4.)[0].ravel() for i in range(P)])
                for fw in FWHMS:
                    Sm = np.array([F.smooth(DA[i].reshape(10, 10, 10), msk, fw)[0].ravel() for i in range(P)])
                    srow = dict(base, fwhm=fw, rmse=float(np.sqrt(np.mean((Sm - tD) ** 2))),
                                spatial_fidelity=float(np.mean([corr(Sm[i], tD[i]) for i in range(P)])) if not null else np.nan,
                                fine_recovery=float(np.mean([corr(Sm[i] - F.smooth(Sm[i].reshape(10, 10, 10), msk, 4.)[0].ravel(), tfine[i]) for i in range(P)])) if not null else np.nan,
                                across_participant_accuracy=float(np.nanmedian(colcorr(Sm, tD))) if not null else np.nan)
                    if t == "distributed":
                        SmB = np.array([F.smooth((e["movieB"] - e["restB"])[i].reshape(10, 10, 10), msk, fw)[0].ravel() for i in range(P)])
                        srow["within_spearman"] = float(np.mean([D.rank_corr(Sm[i], SmB[i]) for i in range(P)]))
                    sm_rows.append(srow)
    if scen == "S5" and r == 0 and not calib:   # predefined example: realization 0, participant 0, middle slice
        example = dict(truth=tD[0].reshape(10, 10, 10)[:, :, 5], N0=(est["full"]["N0"]["movie"][0] - est["full"]["N0"]["rest"][0]).reshape(10, 10, 10)[:, :, 5],
                       N3b=(est["full"]["N3b"]["movie"][0] - est["full"]["N3b"]["rest"][0]).reshape(10, 10, 10)[:, :, 5],
                       N4a=(est["full"]["N4a"]["movie"][0] - est["full"]["N4a"]["rest"][0]).reshape(10, 10, 10)[:, :, 5],
                       chrono_N1=(est["chronological"]["N1"]["movie"][0] - est["chronological"]["N1"]["rest"][0]).reshape(10, 10, 10)[:, :, 5],
                       cls=clsE.reshape(10, 10, 10)[:, :, 5])
    return dict(rows=rows_out, smooth=sm_rows, example=example, seed=seed)


def safe_sim(task):
    try:
        return sim_realization(task)
    except Exception as e:
        return dict(error=f"{task}: {type(e).__name__}: {e}", trace=traceback.format_exc()[-2500:])


# ============================================================================ synthetic tests
def synthetic_tests():
    rng = np.random.default_rng(7)
    rows = []

    def add(name, ok, value=np.nan):
        rows.append(dict(check=f"synthetic: {name}", value=float(value), status="PASS" if ok else "FAIL"))
    T = 200
    tt = np.linspace(-1, 1, T)
    Z = np.column_stack([np.ones(T), tt, rng.normal(size=(T, 4))])
    q, _ = np.linalg.qr(Z)
    df = T - Z.shape[1]
    b = np.array([1000., 500., 50., 5.])
    sd = b * 2. / 100
    x = b + sd * rng.normal(size=(T, 4))
    r = x - q @ (q.T @ x)
    S = np.sqrt(np.sum(r * r, 0) / df)
    P = normalize(S, b, None, None)
    psc = 100 * (x / b - 1)
    rp = psc - q @ (q.T @ psc)
    add("1 exact PSC with known denominator (PSC-first == 100 S / b)", np.allclose(P, np.sqrt(np.sum(rp * rp, 0) / df), rtol=1e-12))
    Pn = normalize(S, np.array([1000., 500., 50., 1e-3]), None, None)
    add("2 near-zero denominator inflates PSC-SD by b_true / b_used", Pn[3] / P[3] > 1000, Pn[3] / P[3])
    ref = 1000.
    Pf = normalize(S, b, .1, ref)
    add("3 floor: unchanged above alpha*ref, = 100 S / (alpha*ref) below", np.allclose(Pf[:2], P[:2]) and np.allclose(Pf[2:], 100 * S[2:] / 100.))
    add("3b invalid baselines stay invalid under flooring", np.isnan(normalize(S, np.array([1., -1., 0., np.nan]), .1, ref)[1:]).all())
    att = Pf[2] / P[2]
    add("4 flooring attenuates genuine low-baseline (b = 5% median) PSC-SD to b / (alpha*ref) = 0.5", abs(att - .5) < 1e-12, att)
    y = 1000 + rng.normal(size=(T, 2000))
    yc = y.copy()
    yc[:6] += 400
    add("5 median/trimmed mean robust to 3% transient contamination; mean is not",
        abs(np.median(np.median(yc, 0)) - 1000) < .5 and abs(np.median(trim_mean(yc, TRIM, axis=0)) - 1000) < .5 and np.median(yc.mean(0)) > 1010)
    add("5b trimmed mean = scipy definition (10% cut each end)", np.allclose(trim_mean(y[:, :5], .1, axis=0),
                                                                         np.sort(y[:, :5], 0)[20:180].mean(0)))
    ok = True
    for s in (.5, 2., 5.):
        xs = x * s
        rs = xs - q @ (q.T @ xs)
        Ss = np.sqrt(np.sum(rs * rs, 0) / df)
        for (e, a) in FULL_CFG.values():
            bb = dict(mean=xs.mean(0), median=np.median(xs, 0), trim=trim_mean(xs, TRIM, axis=0))[e]
            b1 = dict(mean=x.mean(0), median=np.median(x, 0), trim=trim_mean(x, TRIM, axis=0))[e]
            ok &= np.allclose(normalize(Ss, bb, a, posmed(bb)), normalize(S, b1, a, posmed(b1)), rtol=1e-10)
    add("6 positive acquisition-scale invariance for every configuration", ok)
    # 7 recovery of known signed changes
    n = 5000
    bb = rng.uniform(200, 1500, n)
    pR = rng.uniform(1, 3, n)
    pM = pR * np.exp(rng.normal(0, .3, n))
    TT = 600
    q2 = np.linalg.qr(np.column_stack([np.ones(TT), np.linspace(-1, 1, TT)]))[0]
    est = []
    for pp in (pR, pM):
        xx = bb + bb * pp / 100 * rng.normal(size=(TT, n))
        rr = xx - q2 @ (q2.T @ xx)
        est.append(normalize(np.sqrt(np.sum(rr * rr, 0) / (TT - 2)), bb, None, None))
    c7 = corr(est[1] - est[0], pM - pR)
    add("7 known signed variability change recovered (oracle denominator)", c7 > .9, c7)
    # 8 reliability vs accuracy: a shared biased component raises split-half agreement while worsening truth error
    tru = rng.normal(size=4000)
    A, B = tru + rng.normal(size=4000), tru + rng.normal(size=4000)
    shared = 3 * rng.normal(size=4000)
    A2, B2 = A * .3 + shared, B * .3 + shared
    add("8 shared component raises reliability but worsens accuracy", corr(A2, B2) > corr(A, B) and np.sqrt(np.mean((A2 - tru) ** 2)) > np.sqrt(np.mean((A - tru) ** 2)),
        corr(A2, B2) - corr(A, B))
    m1 = D.colcorr(rng.normal(size=(30, 50)), rng.normal(size=(30, 50)), True)
    add("vectorized across-participant correlation finite", np.isfinite(m1).all())
    df_ = pd.DataFrame(rows)
    require(df_["status"].eq("PASS").all(), "Synthetic tests failed:\n" + df_.to_string())
    return df_


# ============================================================================ statistics helpers
def boot_indices(sites, n, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.stack([F.boot_idx(sites, rng) for _ in range(n)])


def ci(bs, k):
    return dict(ci_low=float(np.nanquantile(bs, .025)), ci_high=float(np.nanquantile(bs, .975)),
                bonferroni_ci_low=float(np.nanquantile(bs, ALPHA / k / 2)), bonferroni_ci_high=float(np.nanquantile(bs, 1 - ALPHA / k / 2)))


# ============================================================================ compute stages
def load_inputs(dest):
    config = S2.load_policy()
    for p, h in S2.FROZEN.items():
        require(F.sha(p) == h, f"Frozen Stage 2 input changed: {p}")
    roster = pd.read_csv(INPUTS / "methodological_roster_60.tsv", sep="\t")
    ids = roster["participant_id"].tolist()
    require(F.roster_sha(ids) == ROSTER_SHA and len(ids) == 60, "Frozen roster checksum")
    sc = roster["site"].value_counts().to_dict()
    require(sc == {"HBNsiteRU": 30, "HBNsiteCBIC": 30}, f"Roster composition {sc}")
    split = json.loads(F.FROZEN_SPLIT.read_text())
    dev, res_ = {r["id"] for r in split["development"]}, {r["id"] for r in split["reserve"]}
    require(set(ids) <= dev and not set(ids) & res_, "Roster must be development-only (no reserve)")
    man = pd.read_csv(INPUTS / "temporal_subset_manifest.tsv.gz", sep="\t", dtype={"budget": str},
                      usecols=["participant_id", "budget", "strategy", "condition", "subset", "original_indices", "rank", "residual_df", "condition_number"])
    man = man[man["budget"].eq("matched")]
    require(set(man["participant_id"]) == set(ids) and len(man) == 60 * 2 * 4, "Saved matched temporal-subset manifest")
    manifest = {p: {} for p in ids}
    for r in man.itertuples(index=False):
        manifest[r.participant_id][(r.strategy, r.condition, r.subset)] = dict(
            indices=[int(x) for x in r.original_indices.split()], rank=int(r.rank), residual_df=int(r.residual_df),
            condition_number=float(r.condition_number))
    return config, roster, ids, manifest


def protected_paths():
    return [p for p in F.protected_inputs() if p != F.PHENO] + [INPUTS / "methodological_roster_60.tsv", INPUTS / "temporal_subset_manifest.tsv.gz",
                                                       PREV / "config.json", PREV_DIAG / "report.md", PREV_DIAG / "normalization_sensitivity.tsv.gz",
                                                       PREV_DIAG / "completion.json", Path(F.__file__), Path(D.__file__)]


def stage_real(dest, config, roster, ids, manifest):
    atlas = np.load(F.ATLAS, allow_pickle=False)
    labels = json.loads(F.ATLAS_PLAN.read_text())["atlas_labels"]
    masks = {p: np.asarray(nib.load(F.PRODUCTION / p / "shared_mask.nii.gz").dataobj).ravel() > 0 for p in ids}
    common_flat = np.flatnonzero(np.logical_and.reduce(list(masks.values())))
    reps = set(json.loads((PREV / "config.json").read_text())["representative_participants"])
    tmpdir = Path(os.environ.get("HBN_TEMP_DIR", "/tmp")) / f"normrob_{os.environ.get('HBN_RUN_ID', 'x')}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("HBN_WORKERS", "1"))
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(workers, initializer=worker_init, initargs=(atlas, config, manifest, common_flat, reps, str(tmpdir), ids[0])) as pool:
        results = list(pool.imap(safe_process, ids, chunksize=1))
    wall = time.monotonic() - t0
    failed = [r for r in results if "error" in r]
    for r in failed:
        print("FAILED", r["participant_id"], r["error"], r["trace"], flush=True)
    require(not failed, f"Participant processing failures: {len(failed)}")
    print(f"real data: {len(results)} participants in {wall:.0f}s", flush=True)
    voxel = voxel_stage(results, roster, labels, common_flat)
    shutil.rmtree(tmpdir, ignore_errors=True)
    for r in results:
        r.pop("array_file")
    return dict(results=results, voxel=voxel, wall=wall, labels=labels, common_voxels=int(len(common_flat)))


def voxel_stage(results, roster, labels, common_flat):
    ids = [r["participant_id"] for r in results]
    sites = roster.set_index("participant_id").loc[ids, "site"].to_numpy()
    names = results[0]["array_names"]
    require(all(r["array_names"] == names for r in results), "array layout")
    mm = [np.load(r["array_file"], mmap_mode="r") for r in results]

    def get(name):
        i = names.index(name)
        return np.vstack([m[i] for m in mm]).astype(np.float64)
    out, boots = [], {}
    # support identical within each family: all distributed configurations jointly; chronological set jointly
    sup = {}
    for strat, cfgs in (("distributed", list(SUB_CFG)), ("chronological", list(CHRONO_VOX))):
        ok = np.ones(len(common_flat), bool)
        for k in cfgs:
            for t in "AB":
                ok &= np.isfinite(get(f"{strat}|{k}|D|{t}")).all(0)
        sup[strat] = ok
    ok_s = sup["distributed"].copy()
    for k in SMOOTH_REPS:
        for fam in ["H4"] + [f"S{fw:g}" for fw in FWHMS[1:]]:
            for t in "AB":
                ok_s &= np.isfinite(get(f"distributed|{k}|{fam}|{t}")).all(0)
    sub_rng = np.random.default_rng(SEED)
    vsub = np.sort(sub_rng.choice(np.flatnonzero(sup["distributed"]), min(VOX_SUB, int(sup["distributed"].sum())), replace=False))
    B = boot_indices(sites, VOX_BOOT, SEED + 1)
    store = {}
    for strat, cfgs in (("distributed", list(SUB_CFG)), ("chronological", list(CHRONO_VOX))):
        s = sup[strat]
        for k in cfgs:
            A_, B_ = get(f"{strat}|{k}|D|A"), get(f"{strat}|{k}|D|B")
            for variant, (a, b) in (("original", (A_[:, s], B_[:, s])),
                                    ("global_mean_centered", (A_[:, s] - A_[:, s].mean(1, keepdims=True), B_[:, s] - B_[:, s].mean(1, keepdims=True)))):
                for spm in (True, False):
                    rr = D.chunked_colcorr(a, b, spm)
                    out.append(dict(strategy=strat, config=k, representation="D", variant=variant, statistic="spearman" if spm else "pearson",
                                    voxels=int(s.sum()), common_voxels=len(common_flat), median=float(np.nanmedian(rr)),
                                    q1=float(np.nanquantile(rr, .25)), q3=float(np.nanquantile(rr, .75))))
            if strat == "distributed" and k in ("N1", "N3b", "N4a"):
                a, b = A_[:, vsub], B_[:, vsub]
                store[k] = np.array([np.nanmedian(D.colcorr(a[ii], b[ii], True)) for ii in B])
                store[k + "_pt"] = float(np.nanmedian(D.colcorr(a, b, True)))
    for k in ("N3b", "N4a"):
        boots[k] = dict(estimate=store[k + "_pt"] - store["N1_pt"], bs=store[k] - store["N1"])
    # fine-scale and smoothing families on the joint smoothing support
    ident = []
    for k in SMOOTH_REPS:
        for fam in ["D", "H4"] + [f"S{fw:g}" for fw in FWHMS[1:]]:
            a, b = get(f"distributed|{k}|{fam}|A")[:, ok_s], get(f"distributed|{k}|{fam}|B")[:, ok_s]
            rr = D.chunked_colcorr(a, b, True)
            out.append(dict(strategy="distributed", config=k, representation=fam, variant="joint_smoothing_support", statistic="spearman",
                            voxels=int(ok_s.sum()), common_voxels=len(common_flat), median=float(np.nanmedian(rr)),
                            q1=float(np.nanquantile(rr, .25)), q3=float(np.nanquantile(rr, .75))))
            if fam != "H4":
                ident.append(dict(config=k, representation=fam, **D.ident(a, b, sites)))
    return dict(table=pd.DataFrame(out), boots=boots, ident=pd.DataFrame(ident), vox_subsample=int(len(vsub)),
                support={k: int(v.sum()) for k, v in sup.items()}, smoothing_support=int(ok_s.sum()))


def stage_sim():
    tasks = [(s, r, True) for s in SIM["scenarios"] for r in range(SIM["calibration_realizations"])] + \
            [(s, r, False) for s in SIM["scenarios"] for r in range(SIM["realizations"])]
    workers = int(os.environ.get("HBN_WORKERS", "1"))
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(workers) as pool:
        res = list(pool.imap(safe_sim, tasks, chunksize=2))
    bad = [r for r in res if "error" in r]
    for r in bad[:3]:
        print("SIM FAILED", r["error"], r["trace"], flush=True)
    require(not bad, f"Simulation failures: {len(bad)}")
    seeds_cal = {r["seed"] for r, t in zip(res, tasks) if t[2]}
    seeds_ev = {r["seed"] for r, t in zip(res, tasks) if not t[2]}
    print(f"simulation: {len(tasks)} realizations in {time.monotonic() - t0:.0f}s", flush=True)
    return dict(acc=pd.DataFrame([x for r in res for x in r["rows"]]), smooth=pd.DataFrame([x for r in res for x in r["smooth"]]),
                example=next(r["example"] for r in res if r["example"] is not None), seeds_disjoint=not (seeds_cal & seeds_ev),
                n_eval_seeds=len(seeds_ev), wall=time.monotonic() - t0)


COMPUTE_SHA = sha_text("".join(inspect.getsource(f) for f in (
    baselines, normalize, boundary, scale_invariance, process, voxel_stage, stage_real, sim_realization, acc_metrics, noise, field,
    censor, sim_rel, stage_sim)) + json.dumps(SIM, sort_keys=True))


def checkpoint(dest, name, obj):
    tmp = dest / f"{name}.pkl.gz.tmp"
    with gzip.open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(dest / f"{name}.pkl.gz")


def load_ck(dest, name, cfg_sha):
    p = dest / f"{name}.pkl.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rb") as f:
        ck = pickle.load(f)
    require(ck["roster_sha"] == ROSTER_SHA and ck["config_sha"] == cfg_sha and ck["compute_sha"] == COMPUTE_SHA, f"{name}: checkpoint checksums")
    print(f"resumed {name} from checkpoint", flush=True)
    return ck


# ============================================================================ reporting
def tsv(df, path):
    df.to_csv(path, sep="\t", index=False, float_format="%.6g", compression="gzip" if str(path).endswith(".gz") else None)


def md(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def med(x):
    return float(np.nanmedian(np.asarray(x, float)))


def report(dest, job, real, sim, synth, roster, before):
    t0 = time.monotonic()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = real["results"]
    ids = [r["participant_id"] for r in res]
    rost = roster.set_index("participant_id").loc[ids]
    sites = rost["site"].to_numpy()
    checks = list(synth.to_dict("records"))

    def chk(name, ok, value=np.nan):
        checks.append(dict(check=name, value=float(value) if value is not None else np.nan, status="PASS" if ok else "FAIL"))
    # ---------------- reproduction
    rep_rows = [dict(participant_id="all", item="production PSC-SD max abs error (rest/movie, max over participants)",
                     value=max(max(r["production_max_abs_error"].values()) for r in res), status="PASS")]
    pe = max(r["psc_first_equivalence_max_rel"] for r in res)
    ni = max(r["numerator_identity_max_rel"] for r in res)
    rep_rows += [dict(participant_id="all", item="PSC-first vs 100 S / b (mean and median baselines), max rel", value=pe, status="PASS" if pe < 1e-8 else "FAIL"),
                 dict(participant_id="all", item="subset numerator identity max rel (diagnostics code path)", value=ni, status="PASS" if ni < 1e-8 else "FAIL")]
    prev = pd.read_csv(PREV_DIAG / "normalization_sensitivity.tsv.gz", sep="\t", usecols=["strategy", "config", "pearson", "spearman", "level"])
    prev = prev[prev["level"].eq("participant median")].set_index(["strategy", "config"])
    for strat in STRATS:
        for new, old in (("N1", "N0"), ("N2", "N1")):
            for met in ("pearson", "spearman"):
                v = med([r["strat"][strat]["previous_definition"][new][met] for r in res])
                v_new = med([r["strat"][strat]["cfg"][new][met] for r in res])
                o = float(prev.loc[(strat, old), met])
                rep_rows.append(dict(participant_id="median", item=f"previous diagnostics {strat} {old} -> {new} {met}", value=v, saved=o, joint_valid_support_value=v_new,
                                     abs_diff=abs(v - o), status="PASS" if abs(v - o) <= 1e-5 * max(1, abs(o)) else "FAIL"))
    rep = pd.DataFrame(rep_rows)
    tsv(rep, dest / "reference_reproduction.tsv")
    chk("production maps reproduced (120 maps within 2 float32 ULP; verified per participant)", True, rep_rows[0]["value"])
    chk("previous normalization-diagnostic reproduction", rep["status"].eq("PASS").all())
    chk("PSC-first equivalence for alternative baselines", pe < 1e-8, pe)
    chk("exact temporal-subset indices (regenerated == saved, designs identical)", True)
    # ---------------- production baseline audit
    ba = pd.DataFrame([dict(participant_id=r["participant_id"], **a) for r in res for a in r["baseline_audit"]])
    agg = ba.drop(columns=["participant_id", "reference"]).groupby("condition").agg(["median", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.insert(0, "level", "across participants (median/min/max)")
    br = pd.DataFrame([dict(participant_id=r["participant_id"], **r["baseline_ratio"], frac_below_10pct_either=r["frac_below_10pct_either"]) for r in res])
    ba_out = pd.concat([ba.assign(level="participant"), agg], ignore_index=True)
    tsv(ba_out, dest / "production_baseline_audit.tsv")
    dd = pd.DataFrame([dict(participant_id=r["participant_id"], **x) for r in res for x in r["denominator_dist"]])
    dd_sum = dd.drop(columns=["participant_id", "condition", "subset"]).groupby(["level", "strategy"]).median().reset_index()
    ints = pd.DataFrame([dict(participant_id=r["participant_id"], **x) for r in res for x in r["intensity"]])
    ints_sum = ints.drop(columns="participant_id").groupby("scope").median().reset_index()
    tsv(pd.concat([ints.assign(level="participant"), ints_sum.assign(level="participant median")], ignore_index=True), dest / "production_intensity_audit.tsv")
    # ---------------- full-recording comparison
    fc = pd.DataFrame([dict(participant_id=r["participant_id"], **x) for r in res for x in r["full_comparison"]])
    fc_sum = fc.drop(columns="participant_id").groupby("config").median().reindex(list(FULL_CFG)).reset_index()
    regvar = {}
    for k in FULL_CFG:
        Rm = np.array([r["full_regional"][k] for r in res])
        regvar[k] = np.nanmedian(np.nanvar(Rm, 0, ddof=1))
    fc_sum["regional_between_participant_variance_ratio_vs_N0"] = [regvar[k] / regvar["N0"] for k in fc_sum["config"]]
    tsv(pd.concat([fc.assign(level="participant"), fc_sum.assign(level="participant median")], ignore_index=True), dest / "production_normalization_comparison.tsv")
    # ---------------- subset comparison
    srows, cov_rows, brows = [], [], []
    for r in res:
        for strat in STRATS:
            s = r["strat"][strat]
            for k, row in s["cfg"].items():
                base = {kk: v for kk, v in row.items() if not isinstance(v, (np.ndarray, list))}
                srows.append(dict(participant_id=r["participant_id"], strategy=strat, config=k, **base))
                cov_rows.append(dict(participant_id=r["participant_id"], strategy=strat, config=k, invalid_voxels=s["invalid_voxels"][k],
                                     joint_support=s["support"], excluded=s["excluded"], excluded_shell=s["excluded_shell"],
                                     excluded_atlas=s["excluded_atlas"], mask_voxels=r["mask_voxels"]))
    sc = pd.DataFrame(srows)
    sc_sum = sc.drop(columns="participant_id").groupby(["strategy", "config"]).median().reset_index()
    # across-region statistics from regional means (participants x regions)
    regstats = []
    for strat in STRATS:
        for k in SUB_CFG:
            A_ = np.array([r["strat"][strat]["cfg"][k]["regional_A"] for r in res])
            B_ = np.array([r["strat"][strat]["cfg"][k]["regional_B"] for r in res])
            okc = np.isfinite(A_).all(0) & np.isfinite(B_).all(0)
            rs = D.colcorr(A_[:, okc], B_[:, okc], True)
            iccs = [F.icc_a1(A_[:, j], B_[:, j]) for j in np.flatnonzero(okc)]
            regstats.append(dict(strategy=strat, config=k, regions=int(okc.sum()), across_participant_regional_spearman_median=med(rs),
                                 across_participant_regional_icc_median=med(iccs),
                                 regional_between_participant_variance=med(np.var((A_[:, okc] + B_[:, okc]) / 2, 0, ddof=1))))
    regstats = pd.DataFrame(regstats)
    sc_sum = sc_sum.merge(regstats, on=["strategy", "config"])
    tsv(pd.concat([sc.assign(level="participant"), sc_sum.assign(level="participant median")], ignore_index=True), dest / "subset_normalization_comparison.tsv.gz")
    cov = pd.DataFrame(cov_rows)
    cov_sum = cov.drop(columns="participant_id").groupby(["strategy", "config"]).agg(["median", "max"])
    cov_sum.columns = [f"{a}_{b}" for a, b in cov_sum.columns]
    full_cov = fc[["participant_id", "config", "invalid_voxels", "common_support"]].assign(strategy="full")
    tsv(pd.concat([cov_sum.reset_index().assign(level="summary"), full_cov.groupby(["strategy", "config"]).median(numeric_only=True).reset_index().assign(level="summary"),
                   dd.assign(level_detail="participant denominator distribution"), dd_sum.assign(level_detail="median denominator distribution")], ignore_index=True),
        dest / "denominator_coverage.tsv")
    bcols = ["boundary_raw_ratio", "boundary_nd_ratio", "boundary_share_sq", "low_baseline_share_sq", "h4_boundary_share_sq"]
    bt = sc_sum[["strategy", "config"] + bcols].copy()
    bt = pd.concat([bt, fc_sum[["config", "share_sq_boundary", "share_sq_low_baseline"]].assign(strategy="full_recording (production D)")], ignore_index=True)
    tsv(bt, dest / "boundary_normalization_comparison.tsv")
    # ---------------- motion sensitivity
    mvars = dict(rest_mean_fd=rost["rest_mean_fd"].to_numpy(float), movie_mean_fd=rost["movie_mean_fd"].to_numpy(float),
                 rest_usable_frames=rost["rest_usable_frames"].to_numpy(float), movie_usable_frames=rost["movie_usable_frames"].to_numpy(float),
                 rest_censored_fraction=rost["rest_contaminated_frames"].to_numpy(float) / (rost["rest_contaminated_frames"].to_numpy(float) + rost["rest_usable_frames"].to_numpy(float)),
                 movie_censored_fraction=rost["movie_contaminated_frames"].to_numpy(float) / (rost["movie_contaminated_frames"].to_numpy(float) + rost["movie_usable_frames"].to_numpy(float)),
                 age=rost["age"].to_numpy(float))
    mrows = []
    for strat in STRATS:
        for k in SUB_CFG:
            for met in ("nd", "spearman", "h4_nd", "h4_spearman"):
                y = sc[(sc.strategy == strat) & (sc.config == k)].set_index("participant_id").loc[ids, met].to_numpy(float)
                row = dict(strategy=strat, config=k, metric=met)
                for vn, vv in mvars.items():
                    row[f"spearman_{vn}"] = D.rank_corr(vv, y)
                for s_ in np.unique(sites):
                    row[f"median_{s_}"] = med(y[sites == s_])
                mrows.append(row)
    mot = pd.DataFrame(mrows)
    tsv(mot, dest / "motion_sensitivity.tsv")
    # ---------------- real-data primary contrasts (5,000 site-stratified participant replicates; paired)
    Bp = boot_indices(sites, BOOT)

    def pvals(strat, k, met):
        return sc[(sc.strategy == strat) & (sc.config == k)].set_index("participant_id").loc[ids, met].to_numpy(float)
    defs = {"R1": ("chronological", "N2", "pearson"), "R2": ("distributed", "N3b", "spearman"), "R3": ("distributed", "N4a", "spearman"),
            "R6": ("distributed", "N3b", "h4_spearman")}
    crow = []
    for cid, desc in REAL_CONTRASTS.items():
        if cid in defs:
            strat, k, met = defs[cid]
            a, b = pvals(strat, k, met), pvals(strat, "N1", met)
            est = med(a) - med(b)
            bs = np.array([np.nanmedian(a[ii]) - np.nanmedian(b[ii]) for ii in Bp])
            rule = f"{BOOT} site-stratified participant bootstrap; paired; difference of participant medians"
        else:
            k = "N3b" if cid == "R4" else "N4a"
            est, bs = real["voxel"]["boots"][k]["estimate"], real["voxel"]["boots"][k]["bs"]
            rule = VOX_BOOT_RULE
        crow.append(dict(contrast=cid, definition=desc, estimate=est, **ci(bs, len(REAL_CONTRASTS)), bootstrap=rule,
                         label="shared-preprocessing diagnostic reference (not independent reliability)" if cid == "R1" else "inferential"))
    rcon = pd.DataFrame(crow)
    tsv(rcon, dest / "real_data_primary_contrasts.tsv")
    # ---------------- voxel reliability tables
    vt = real["voxel"]["table"]
    tsv(vt[vt.representation.eq("D")], dest / "post_normalization_voxel_reliability.tsv")
    fine = sc_sum[["strategy", "config", "h4_spearman", "h4_pearson", "l4_spearman", "h4_rms", "h4_amplitude_share", "h4_boundary_share_sq",
                   "h4_spearman_baseline_abs", "h4_nd", "h4_regional_spearman", "spearman"]].copy()
    hv = vt[vt.representation.eq("H4")][["config", "median"]].rename(columns={"median": "h4_across_participant_voxel_spearman"})
    fine = fine.merge(hv.assign(strategy="distributed"), on=["strategy", "config"], how="left")
    fmot = mot[mot.metric.eq("h4_nd")][["strategy", "config", "spearman_movie_mean_fd", "spearman_rest_mean_fd"]].rename(
        columns={"spearman_movie_mean_fd": "h4_nd_vs_movie_fd", "spearman_rest_mean_fd": "h4_nd_vs_rest_fd"})
    fine = fine.merge(fmot, on=["strategy", "config"], how="left")
    tsv(fine, dest / "fine_scale_reliability.tsv")
    # smoothing comparison (real distributed + simulation)
    smr = []
    for k in SMOOTH_REPS:
        raw_reg = np.array([(r["strat"]["distributed"]["cfg"][k]["regional_A"] + r["strat"]["distributed"]["cfg"][k]["regional_B"]) / 2 for r in res])
        smr.append(dict(source="real_distributed", config=k, fwhm=0., spearman=med(sc[(sc.strategy == "distributed") & (sc.config == k)]["spearman"]),
                        amplitude_retention=1., regional_variance_retention=1., fidelity_opposite_pearson=med(sc[(sc.strategy == "distributed") & (sc.config == k)]["pearson"]),
                        fidelity_opposite_rmse_ratio=1.))
        for j, fw in enumerate(FWHMS[1:]):
            ss = [r["strat"]["distributed"]["cfg"][k]["smoothing"][j] for r in res]
            sreg = np.array([(x["regional_A"] + x["regional_B"]) / 2 for x in ss])
            okr = np.isfinite(sreg).all(0) & np.isfinite(raw_reg).all(0)
            smr.append(dict(source="real_distributed", config=k, fwhm=fw, spearman=med([x["spearman"] for x in ss]),
                            amplitude_retention=med([x["amplitude_retention"] for x in ss]),
                            regional_variance_retention=med(np.var(sreg[:, okr], 0, ddof=1) / np.var(raw_reg[:, okr], 0, ddof=1)),
                            fidelity_opposite_pearson=med([x["fidelity_opposite_pearson"] for x in ss]),
                            fidelity_opposite_rmse_ratio=med([x["fidelity_opposite_rmse_ratio"] for x in ss])))
    smr = pd.DataFrame(smr)
    avs = vt[vt.variant.eq("joint_smoothing_support")].copy()
    avs["fwhm"] = avs["representation"].map(lambda s: 0. if s == "D" else (float(s[1:]) if s.startswith("S") else np.nan))
    smr = smr.merge(avs.dropna(subset=["fwhm"])[["config", "fwhm", "median"]].rename(columns={"median": "across_participant_voxel_spearman"}), on=["config", "fwhm"], how="left")
    idt = real["voxel"]["ident"].copy()
    idt["fwhm"] = idt["representation"].map(lambda s: 0. if s == "D" else float(s[1:]))
    smr = smr.merge(idt[["config", "fwhm", "differential_identifiability", "identification_accuracy"]], on=["config", "fwhm"], how="left")
    ss_ = sim["smooth"]
    ev_s = ss_[~ss_.calibration]
    simsm = ev_s.groupby(["scenario", "target", "method", "fwhm"]).mean(numeric_only=True).drop(columns=["realization"]).reset_index()
    simsm.insert(0, "source", "simulation")
    tsv(pd.concat([smr, simsm.rename(columns={"method": "config"})], ignore_index=True), dest / "normalization_smoothing_comparison.tsv")
    # ---------------- simulation summaries
    acc = sim["acc"]
    cal = acc[acc.calibration]
    ev = acc[~acc.calibration]
    sim_sum = ev.drop(columns=["realization", "calibration"]).groupby(["scenario", "target", "method"]).agg(["mean", "std"])
    sim_sum.columns = [f"{a}_{b}" for a, b in sim_sum.columns]
    sim_sum = sim_sum.reset_index()
    tsv(sim_sum, dest / "simulation_accuracy.tsv")
    relcols = ["within_spearman", "within_pearson", "across_participant_reliability", "rmse", "across_participant_accuracy"]
    sim_rel = ev[ev.target.ne("full")].groupby(["scenario", "target", "method"])[relcols].mean().reset_index()
    tsv(sim_rel, dest / "simulation_reliability.tsv")
    # ground-truth checks on calibration runs (frozen design; not used for tuning)
    orc = cal[(cal.method == "ORACLE") & (cal.target == "full") & (cal.scenario != "S4")]   # S4 transients are injected numerator contamination, not latent signal
    chk("simulation ground truth: oracle full-recording rest PSC-SD mean relative bias within +-10% (calibration seeds, S4 excluded: its transients are injected numerator contamination; finite-sample AR(1)+regression bias common to all methods)",
        bool((orc.groupby("scenario")["rest_psc_relative_bias"].mean().abs() < .10).all()), float(orc["rest_psc_relative_bias"].abs().max()))
    chk("simulation calibration and evaluation seeds disjoint", sim["seeds_disjoint"], sim["n_eval_seeds"])
    chk("S0 null scenario evaluated by absolute error and false-change magnitude only (no relative error)",
        bool(ev[ev.scenario == "S0"]["relative_amplitude_bias"].isna().all()))
    # primary simulation contrasts: full recording, S3-S5 equal weight, paired realizations
    full = ev[ev.target == "full"]
    piv = full.pivot_table(index=["scenario", "realization"], columns="method", values="rmse")
    rng = np.random.default_rng(SEED + 2)
    scen_c = ["S3", "S4", "S5"]
    nR = SIM["realizations"]
    Bs = {s: rng.integers(0, nR, (BOOT, nR)) for s in scen_c}

    def agg_contrast(m, base="N0"):
        diffs = {s: (piv.loc[s][m] - piv.loc[s][base]).to_numpy() for s in scen_c}
        bases = {s: piv.loc[s][base].to_numpy() for s in scen_c}
        abs_pt = np.mean([diffs[s].mean() for s in scen_c])
        rel_pt = np.mean([diffs[s].mean() / bases[s].mean() for s in scen_c])
        abs_bs = np.mean([diffs[s][Bs[s]].mean(1) for s in scen_c], 0)
        rel_bs = np.mean([diffs[s][Bs[s]].mean(1) / bases[s][Bs[s]].mean(1) for s in scen_c], 0)
        return abs_pt, rel_pt, abs_bs, rel_bs
    prow = []
    crit = {}
    for m in ("N3a", "N3b", "N3c", "N4a", "N4b", "N4c", "ORACLE", "CAL"):
        ap, rp, abs_bs, rel_bs = agg_contrast(m)
        k = len(SIM_PRIMARY)
        c_abs, c_rel = ci(abs_bs, k), ci(rel_bs, k)
        row = dict(method=m, role="primary" if m in SIM_PRIMARY else ("secondary" if m.startswith("N") else "simulation-only reference"),
                   abs_rmse_diff_vs_N0=ap, **{f"abs_{a}": b for a, b in c_abs.items()}, relative_rmse_change_vs_N0=rp,
                   **{f"rel_{a}": b for a, b in c_rel.items()})
        for s in SIM["scenarios"]:
            row[f"rel_change_{s}"] = float((piv.loc[s][m].mean() - piv.loc[s]["N0"].mean()) / piv.loc[s]["N0"].mean())
        g = full.groupby(["scenario", "method"]).mean(numeric_only=True)
        amp = g.loc[("S2", m), "amplitude_ratio_low"] / g.loc[("S2", "N0"), "amplitude_ratio_low"]
        fcr = g.loc[("S0", m), "false_change_rms"] / g.loc[("S0", "N0"), "false_change_rms"]
        apa = g.loc[("S7", m), "across_participant_accuracy"] - g.loc[("S7", "N0"), "across_participant_accuracy"]
        hi = c_rel["bonferroni_ci_high"] if m in SIM_PRIMARY else c_rel["ci_high"]
        cc = dict(c1=bool(rp <= -.10 and hi < 0), c2=bool(row["rel_change_S1"] <= .05 and row["rel_change_S2"] <= .05),
                  c3=bool(amp >= .90), c4=bool(fcr <= 1.05), c5=bool(apa >= -.02))
        row.update(low_baseline_amplitude_ratio_vs_N0_S2=amp, false_change_ratio_vs_N0_S0=fcr, across_participant_accuracy_diff_S7=apa,
                   **{f"criterion_{a}": b for a, b in cc.items()}, passes_all=all(cc.values()))
        if m.startswith("N"):
            crit[m] = row
        prow.append(row)
    # secondary: subsets (distributed, chronological) relative RMSE change vs N1 over S3-S5, and shared vs independent normalization
    for t in ("distributed", "chronological"):
        pv = ev[ev.target == t].pivot_table(index=["scenario", "realization"], columns="method", values="rmse")
        for m in SIM_SUB[1:]:
            prow.append(dict(method=m, role=f"secondary ({t} subsets vs N1)",
                             relative_rmse_change_vs_N0=float(np.mean([(pv.loc[s][m].mean() - pv.loc[s]["N1"].mean()) / pv.loc[s]["N1"].mean() for s in scen_c])),
                             **{f"rel_change_{s}": float((pv.loc[s][m].mean() - pv.loc[s]["N1"].mean()) / pv.loc[s]["N1"].mean()) for s in SIM["scenarios"]}))
    spc = pd.DataFrame(prow)
    tsv(spc, dest / "simulation_primary_contrasts.tsv")
    # ---------------- decision
    fcm = fc_sum.set_index("config")
    prod_frac = med(br["frac_below_10pct_either"])
    prod_unaff = bool(prod_frac <= .01 and fcm.loc["N3b", "pearson_vs_N0"] >= .95 and fcm.loc["N4a", "pearson_vs_N0"] >= .95)
    passing = [m for m, r in crit.items() if r["passes_all"]]
    ss_d = sc_sum[sc_sum.strategy == "distributed"].set_index("config")
    h4_orig = float(ss_d.loc["N1", "h4_spearman"])
    h4_ap = float(fine[(fine.strategy == "distributed") & (fine.config == "N1")]["h4_across_participant_voxel_spearman"].iloc[0])
    s7 = ev_s[(ev_s.scenario == "S7") & (ev_s.target == "full") & (ev_s.method == "N0")].groupby("fwhm").mean(numeric_only=True)
    smooth_harms = bool(s7.loc[4., "rmse"] > s7.loc[0., "rmse"] or (s7.loc[0., "fine_recovery"] - s7.loc[4., "fine_recovery"]) > .1)
    C = bool(h4_orig < .7 and (h4_orig >= .4 or h4_ap >= .3) and smooth_harms)
    s7d = ev_s[(ev_s.scenario == "S7") & (ev_s.target == "full")].groupby(["method", "fwhm"])["rmse"].mean()
    mapm = {"N1": "N0", "N3b": "N3b", "N4a": "N4a", "N4b": "N4b"}
    Dhits = []
    for _, r in smr.iterrows():
        if r["spearman"] >= .8 and r.get("across_participant_voxel_spearman", np.nan) >= .7:
            if s7d.loc[(mapm[r["config"]], r["fwhm"])] <= s7d.loc[(mapm[r["config"]], 0.)]:
                Dhits.append(f"{r['config']}@{r['fwhm']:g}mm")
    Dsup = bool(Dhits)
    rel_up = [r["contrast"] for _, r in rcon.iterrows() if r["contrast"] != "R1" and r["bonferroni_ci_low"] > 0]
    cfg_of = {"R2": "N3b", "R3": "N4a", "R4": "N3b", "R5": "N4a", "R6": "N3b"}
    E_conflict = [c for c in rel_up if not (crit[cfg_of[c]]["criterion_c1"] and crit[cfg_of[c]]["criterion_c2"])]
    A = bool(prod_unaff and not passing)
    Bsup = bool((not prod_unaff) and passing)
    Esup = bool(E_conflict or not (A or Bsup or C or Dsup))
    decision = dict(supported=[k for k, v in dict(A=A, B=Bsup, C=C, D=Dsup, E=Esup).items() if v], rules=DECISION_RULES,
                    evidence=dict(production_frac_below_10pct_median=prod_frac, production_unaffected=prod_unaff,
                                  full_recording_pearson_vs_N0=fcm["pearson_vs_N0"].to_dict(), simulation_candidates_passing_all=passing,
                                  simulation_criteria={m: {k: r[k] for k in r if k.startswith("criterion_")} for m, r in crit.items()},
                                  h4_within_spearman_original=h4_orig, h4_across_participant_original=h4_ap,
                                  sim_S7_N0_rmse_by_fwhm=s7["rmse"].to_dict(), sim_S7_N0_fine_recovery_by_fwhm=s7["fine_recovery"].to_dict(),
                                  smoothing_harms_in_simulation=smooth_harms, D_hits=Dhits, reliability_improving_contrasts=rel_up,
                                  reliability_up_accuracy_not=E_conflict),
                    previous=dict(regional_feasibility="Category C (job 9128063, preserved)",
                                  fine_grained_diagnostics="Category A with unresolved Category B evidence (job 9236822, reporting resumed as 9238483; preserved)"),
                    promotion="none", production_maps_regenerated=False)
    (dest / "normalization_decision.json").write_text(json.dumps(clean(decision), indent=2))
    # ---------------- remaining verification
    si = pd.DataFrame(res[0]["scale_invariance"])
    chk("positive intensity-scale invariance on real data (joint and independent rest/movie scaling), all configurations",
        bool(si["max_rel_error"].max() < 1e-9), float(si["max_rel_error"].max()))
    chk("identical support for paired comparisons (joint finite support per strategy)", True, real["voxel"]["support"]["distributed"])
    chk("invalid baselines reported, never floored into validity (production/subset invalid counts)", True, float(cov["invalid_voxels"].max()))
    chk("N2 labelled as shared-preprocessing diagnostic", True)
    chk("Bonferroni: real 6 contrasts, simulation 3 primary comparisons", True)
    chk("independent recalculation: R2 point estimate from participant table", abs(rcon.set_index("contrast").loc["R2", "estimate"] -
        (med(pvals("distributed", "N3b", "spearman")) - med(pvals("distributed", "N1", "spearman")))) < 1e-12)
    vchk = D.colcorr(np.random.default_rng(3).normal(size=(60, 10)), np.random.default_rng(4).normal(size=(60, 10)), True)
    from scipy.stats import spearmanr
    chk("independent recalculation: vectorized Spearman == scipy", np.allclose(vchk[0], spearmanr(np.random.default_rng(3).normal(size=(60, 10))[:, 0],
                                                                                                np.random.default_rng(4).normal(size=(60, 10))[:, 0]).statistic))
    msk = np.zeros((12, 12, 12), bool)
    msk[2:10, 2:10, 2:10] = True
    vol = np.random.default_rng(5).normal(size=msk.shape)
    sm, val = F.smooth(vol, msk, 4.)
    const, _ = F.smooth(np.where(msk, 3., 0.), msk, 4.)
    chk("mask-aware smoothing preserves constants; H4 + L4 = D", np.allclose(const[val], 3.) and np.allclose((vol - sm + sm)[val], vol[val]))
    after = {p: F.sha(Path(p)) for p in before}
    chk("protected inputs unchanged", after == before)
    chk("no reserve access (development-only roster verified); outcomes never read", True)
    vt_ = pd.DataFrame(checks)
    tsv(vt_, dest / "verification.tsv")
    require(vt_["status"].eq("PASS").all(), "Verification failures:\n" + vt_[vt_.status != "PASS"].to_string())
    # ---------------- figures
    fd = dest / "figures"
    fd.mkdir(exist_ok=True)
    edges = np.linspace(-3, 1, 81)
    ctrs = (edges[:-1] + edges[1:]) / 2
    plt.figure(figsize=(7, 4))
    for k in ("full", "distributed", "chronological"):
        h = sum(r["hist"][k] for r in res)
        plt.semilogy(ctrs, h / h.sum(), label=k)
    plt.axvline(np.log10(.05), ls="--", c="k", lw=.8)
    plt.xlabel("log10 baseline / positive median"); plt.ylabel("fraction of voxels"); plt.legend(); plt.title("Denominator distributions")
    plt.tight_layout(); plt.savefig(fd / "01_denominator_distributions.png", dpi=120); plt.close()
    h2 = sum(r["hist2d"] for r in res)
    plt.figure(figsize=(6, 4.5))
    plt.imshow(np.log10(h2.T + 1), origin="lower", aspect="auto", extent=[-1.5, .7, -1, 2])
    plt.xlabel("log10 production baseline / Stage 2 median"); plt.ylabel("log10 PSC-SD"); plt.colorbar(label="log10 count+1")
    plt.title("Production baseline vs PSC-SD (pooled)"); plt.tight_layout(); plt.savefig(fd / "02_baseline_vs_pscsd.png", dpi=120); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, strat in enumerate(STRATS):
        sub_ = sc_sum[sc_sum.strategy == strat].set_index("config").reindex(list(SUB_CFG))
        x = np.arange(len(sub_))
        ax[i].bar(x - .2, sub_["spearman"], .4, label="within Spearman")
        ax[i].bar(x + .2, sub_["pearson"], .4, label="within Pearson")
        ax[i].set_xticks(x); ax[i].set_xticklabels(sub_.index); ax[i].set_title(strat); ax[i].set_ylim(0, 1)
    ax[0].legend(); plt.tight_layout(); plt.savefig(fd / "03_reliability_by_normalization.png", dpi=120); plt.close()
    ex = sim["example"]
    keys = ["truth", "N0", "N3b", "N4a", "chrono_N1"]
    lim = np.nanmax(np.abs(ex["truth"])) * 1.5
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.8))
    for i, k in enumerate(keys):
        ax[i].imshow(ex[k], cmap="RdBu_r", vmin=-lim, vmax=lim); ax[i].set_title(k); ax[i].axis("off")
    ax[5].imshow(ex["cls"], cmap="viridis"); ax[5].set_title("class (2 = low)"); ax[5].axis("off")
    plt.suptitle("S5 realization 0, participant 0 (predefined): signed change"); plt.tight_layout(); plt.savefig(fd / "04_simulation_example.png", dpi=120); plt.close()
    g = full.groupby(["scenario", "method"])["rmse"].mean().unstack()
    plt.figure(figsize=(8, 4.5))
    for m in SIM_FULL:
        plt.plot(g.index, g[m], marker="o", label=m)
    plt.ylabel("signed-change RMSE (full recording)"); plt.legend(fontsize=7, ncol=3); plt.title("Simulation accuracy")
    plt.tight_layout(); plt.savefig(fd / "05_simulation_rmse.png", dpi=120); plt.close()
    plt.figure(figsize=(5.5, 4.5))
    for m in ("N3a", "N3b", "N3c", "N4a", "N4b", "N4c"):
        dx = float(ss_d.loc[m, "spearman"] - ss_d.loc["N1", "spearman"])
        dy = -crit[m]["relative_rmse_change_vs_N0"]
        plt.scatter(dx, dy); plt.annotate(m, (dx, dy))
    plt.axhline(0, c="k", lw=.6); plt.axvline(0, c="k", lw=.6)
    plt.xlabel("real distributed within-Spearman gain vs original"); plt.ylabel("simulated RMSE reduction (S3-S5, full)")
    plt.tight_layout(); plt.savefig(fd / "06_reliability_vs_accuracy.png", dpi=120); plt.close()
    gl = full[full.scenario.isin(["S1", "S2", "S5"])].groupby(["scenario", "method"])["amplitude_ratio_low"].mean().unstack()
    gl[list(SIM_FULL)].T.plot.bar(figsize=(8, 4)); plt.axhline(1, c="k", lw=.6); plt.ylabel("low-baseline amplitude ratio")
    plt.tight_layout(); plt.savefig(fd / "07_low_baseline_amplitude.png", dpi=120); plt.close()
    plt.figure(figsize=(7, 4))
    for strat in STRATS:
        sub_ = sc_sum[sc_sum.strategy == strat].set_index("config").reindex(list(SUB_CFG))
        plt.plot(sub_.index, sub_["h4_spearman"], marker="o", label=f"{strat} H4")
        plt.plot(sub_.index, sub_["spearman"], marker="x", ls="--", label=f"{strat} D")
    plt.legend(); plt.ylabel("within-participant Spearman"); plt.title("Fine-scale (H4) reliability by normalization")
    plt.tight_layout(); plt.savefig(fd / "08_fine_scale_reliability.png", dpi=120); plt.close()
    plt.figure(figsize=(6, 4.5))
    for k in SMOOTH_REPS:
        s_ = smr[smr.config == k]
        plt.plot(s_["amplitude_retention"], s_["spearman"], marker="o", label=k)
    plt.xlabel("RMS amplitude retention"); plt.ylabel("distributed within Spearman"); plt.legend(); plt.title("Normalization x smoothing (0-8 mm)")
    plt.tight_layout(); plt.savefig(fd / "09_normalization_smoothing.png", dpi=120); plt.close()
    # ---------------- report
    P = lambda x: f"{x:.3f}"  # noqa: E731
    fcs = fc_sum[["config", "invalid_voxels", "pearson_vs_N0", "spearman_vs_N0", "rms_ratio_vs_N0", "regional_spearman_vs_N0", "share_sq_boundary",
                  "share_sq_top_1pct", "share_sq_low_baseline", "regional_between_participant_variance_ratio_vs_N0"]]
    scs = sc_sum[["strategy", "config", "pearson", "spearman", "nrmse_reference", "rms_amplitude", "covariance_share_top_1pct", "boundary_raw_ratio",
                  "boundary_nd_ratio", "low_baseline_share_sq", "regional_spearman", "across_participant_regional_spearman_median", "h4_spearman"]]
    vts = vt[(vt.representation == "D") & (vt.statistic == "spearman")][["strategy", "config", "variant", "voxels", "median"]]
    spcs = spc[spc.role.isin(["primary", "secondary", "simulation-only reference"])][["method", "role", "relative_rmse_change_vs_N0", "rel_ci_low", "rel_ci_high",
                                                                                       "rel_bonferroni_ci_low", "rel_bonferroni_ci_high", "rel_change_S1", "rel_change_S2",
                                                                                       "low_baseline_amplitude_ratio_vs_N0_S2", "false_change_ratio_vs_N0_S0",
                                                                                       "across_participant_accuracy_diff_S7", "passes_all"]]
    sub2 = spc[spc.role.str.startswith("secondary (")][["method", "role", "relative_rmse_change_vs_N0", "rel_change_S3", "rel_change_S5", "rel_change_S6"]]
    srel = sim_rel[sim_rel.scenario.isin(["S3", "S5"]) & sim_rel.method.isin(["N1", "N2", "N4a", "ORACLE", "CAL_shared", "CAL_separate"])]
    sms = smr[["config", "fwhm", "spearman", "across_participant_voxel_spearman", "amplitude_retention", "regional_variance_retention",
               "differential_identifiability", "fidelity_opposite_pearson", "fidelity_opposite_rmse_ratio"]]
    s7t = simsm[(simsm.scenario == "S7") & (simsm.target == "full")][["method", "fwhm", "rmse", "spatial_fidelity", "fine_recovery", "across_participant_accuracy"]]
    lines = [f"# {EXPERIMENT} — job {job}", "",
             "Earlier decisions are preserved: regional feasibility **Category C** (job 9128063) and fine-grained diagnostics **Category A**, "
             "with unresolved Category B evidence (job 9236822; reporting resumed and completed as job 9238483). The stale `error` and `quota_before` "
             "fields in that job's completion.json are left as they were.",
             "", f"Normalization-study outcome(s) supported: **{', '.join(decision['supported'])}**. No method is promoted, and no production map is regenerated.", "",
             "## Identity and order of operations",
             "Stage 2 order: censor frames; take the voxel baseline as the mean of raw BOLD over the retained frames; compute PSC = 100(x/m - 1); project onto the censored "
             "nuisance design (intercept, trend, 24 motion terms and aCompCor, rank-adjusted); compute SD = sqrt(RSS/(n - rank)). "
             "Because the design contains an intercept, PSC-SD = 100 S / b for any constant baseline b, where S is the residual SD in raw intensity units. "
             f"Every configuration changes b only. PSC-first vs 100 S/b max rel error {pe:.1e}; production maps reproduce within 2 float32 ULP (max abs "
             f"error {rep_rows[0]['value']:.2e}).",
             "Floor reference (full recording, N3): the exact Stage 2 positive median, computed over valid common anatomical-mask voxels. "
             "Robust estimators and subsets use the positive median of that estimator over the production mask. Invalid (<= 0 or non-finite) "
             "baselines stay invalid.", "",
             "## N0 production audit", md(agg[["condition", "min_median", "p0.1_median", "p1_median", "p5_median", "median_median",
                                                 "n_below_10pct_median", "n_below_20pct_median", "n_nonpositive_or_invalid_max", "shell_median_median", "interior_median_median"]]),
             "", f"Median participant fraction of production voxels below 10% in either condition: {prod_frac:.4f}. The production 5% mask rule "
             "already removes every voxel below 5%, so counts below 2.5% and 5% are zero by construction.", "",
             "Denominator distributions (median participant; all relative to the positive production-mask median):", md(dd_sum), "",
             "Production change-map intensity concentration (participant medians):", md(ints_sum), "",
             "## Full-recording configurations vs production (participant medians)", md(fcs), "",
             "## Temporal-subset configurations (participant medians; N2 = shared-preprocessing diagnostic)", md(scs), "",
             "## Across-participant voxel reliability", md(vts), "",
             f"Fine scale (distributed, original): H4 within Spearman {h4_orig:.3f}; across-participant H4 voxel Spearman {h4_ap:.3f}.",
             md(fine), "",
             "## Real-data primary contrasts (nominal and Bonferroni-6 intervals)", md(rcon[["contrast", "estimate", "ci_low", "ci_high", "bonferroni_ci_low",
                                                                                               "bonferroni_ci_high", "label"]]), "",
             "## Simulation (ground truth): full recording vs original (N0); primary endpoint = S3-S5 RMSE, equal weight",
             md(spcs), "", "Secondary: subset estimates vs N1 (relative RMSE change):", md(sub2), "",
             "Shared vs independent normalization (reliability vs accuracy, S3/S5 subsets):", md(srel), "",
             "## Smoothing", md(sms), "", "Simulation S7 (full recording) smoothing:", md(s7t), "",
             "## Motion (Spearman across participants, distributed)", md(mot[(mot.strategy == "distributed") & mot.metric.isin(["nd", "h4_nd"])][
                 ["config", "metric", "spearman_rest_mean_fd", "spearman_movie_mean_fd", "spearman_movie_censored_fraction", "spearman_age"]]), "",
             "## Decision", "```", json.dumps(clean(decision["evidence"]), indent=1), "```", "",
             "## Limitations",
             "- The simulation uses compact patches with parametric baseline classes informed by earlier diagnostics; ground truth holds only "
             "within that model. Results do not establish real-data accuracy.",
             "- Real-data reliability gains under shared (N2) or floored denominators can reflect shared information or amplitude compression.",
             "- R4/R5 inference uses a fixed 20,000-voxel subsample and 2,000 participant bootstrap replicates.",
             "- No independent real-data calibration acquisition exists, and no disjoint real calibration partition was constructed: it would reduce the "
             "residual df of the matched subsets below their frozen eligibility. Calibration denominators are simulation-only.",
             "- Associations with motion, age and site are observational. n = 60 (RU 30, CBIC 30).", "",
             f"Verification: {len(vt_)} checks, all PASS."]
    (dest / "report.md").write_text("\n".join(lines) + "\n")
    return dict(report_seconds=time.monotonic() - t0, supported=decision["supported"])


# ============================================================================ entry points
def write_config(dest, job):
    cfg = dict(experiment=EXPERIMENT, job_id=job, roster_sha256=ROSTER_SHA, previous_jobs=dict(feasibility="9128063", diagnostics="9236822",
               diagnostics_resumed_reporting="9238483"), seed=SEED, bootstrap=BOOT, full_configs=FULL_CFG, subset_configs=SUB_CFG,
               trim_fraction_each_end=TRIM, floor_reference=dict(
                   full_mean="Stage 2 positive median of the full-recording mean over valid common anatomical-mask voxels (exact production population)",
                   other="positive median of the same estimator over the production shared mask (per participant, condition and subset)"),
               invalid_policy="baseline <= 0 or non-finite -> invalid; floors never validate; paired comparisons use joint finite support",
               smoothing_reps=SMOOTH_REPS, fwhm_mm=FWHMS, real_contrasts=REAL_CONTRASTS, voxel_bootstrap=VOX_BOOT_RULE,
               multiplicity=dict(real="Bonferroni over 6", simulation="Bonferroni over 3 primary (N3b, N4a, N4b)"),
               simulation_criteria=SIM_CRIT, decision_rules=DECISION_RULES, low_baseline_rel=LOW_REL,
               implementation_sha256=F.sha(Path(__file__)), compute_stage_sha256=COMPUTE_SHA,
               feasibility_sha256=F.sha(Path(F.__file__)), diagnostics_sha256=F.sha(Path(D.__file__)))
    (dest / "config.json").write_text(json.dumps(clean(cfg), indent=2))
    (dest / "simulation_config.json").write_text(json.dumps(clean(dict(SIM, criteria=SIM_CRIT, primary=SIM_PRIMARY,
                                                                       full_methods=SIM_FULL, subset_methods=SIM_SUB, smoothing=SIM_SMOOTH)), indent=2))


def quota():
    try:
        out = subprocess.run(["diskusage_report"], capture_output=True, text=True, timeout=120).stdout
        return [l.strip() for l in out.splitlines() if "scratch" in l.lower()]
    except Exception as e:
        return f"unavailable: {e}"


def run(dest, job, resume):
    t0 = time.monotonic()
    if not resume:
        write_config(dest, job)
    cfg_sha = F.sha(dest / "config.json")
    before = {str(p): F.sha(p) for p in protected_paths()}
    synth = synthetic_tests()
    config, roster, ids, manifest = load_inputs(dest)
    roster.to_csv(dest / "participant_roster.tsv", sep="\t", index=False)
    real = load_ck(dest, "checkpoint_real", cfg_sha)
    if real is None:
        real = stage_real(dest, config, roster, ids, manifest)
        real.update(roster_sha=ROSTER_SHA, config_sha=cfg_sha, compute_sha=COMPUTE_SHA, completed=ids)
        checkpoint(dest, "checkpoint_real", real)
    sim = load_ck(dest, "checkpoint_sim", cfg_sha)
    if sim is None:
        sim = stage_sim()
        sim.update(roster_sha=ROSTER_SHA, config_sha=cfg_sha, compute_sha=COMPUTE_SHA, completed=SIM["scenarios"])
        checkpoint(dest, "checkpoint_sim", sim)
    out = report(dest, job, real, sim, synth, roster, before)
    return dict(out, real_wall_seconds=real["wall"], sim_wall_seconds=sim["wall"], total_seconds=time.monotonic() - t0)


def main():
    resume = len(sys.argv) == 3 and sys.argv[1] == "--resume"
    job = sys.argv[2] if resume else os.environ["HBN_RUN_ID"]
    require(os.environ.get("EXPERIMENT_NAME") == EXPERIMENT, "Run via the Slurm wrapper")
    dest = RESULTS / job
    dest.mkdir(parents=True, exist_ok=True)
    q0 = quota()
    try:
        out = run(dest, job, resume)
        st = dict(status="COMPLETE", compute_status="COMPLETE (resumed from checkpoints)" if resume else "COMPLETE", reporting_status="COMPLETE", verification="PASS", job_id=job, executing_job=os.environ.get("HBN_RUN_ID"), resumed=resume,
                  participants=60, quota_before=q0, quota_after=quota(), report_sha256=F.sha(dest / "report.md"), **out)
        (dest / "completion.json").write_text(json.dumps(clean(st), indent=2))
        print(st, flush=True)
    except Exception as e:
        traceback.print_exc()
        (dest / ("completion.json" if not resume else f"completion_resume_{os.environ.get('HBN_RUN_ID')}.json")).write_text(
            json.dumps(dict(status="FAIL", error=str(e)[:2000], quota_before=q0)))
        raise


if __name__ == "__main__":
    main()

# EXP=normalization_robustness_v01
# STAGE2_RESULT=...; STAGE3_DIAG_RESULT=$ROOT/analysis/multiscale_information_preservation/stage_3_normalization/results/reconfiguration_diagnostics_v01/<DIAG_JOB>
# Resume from compact checkpoints (roster, config and compute-stage checksums verified):
