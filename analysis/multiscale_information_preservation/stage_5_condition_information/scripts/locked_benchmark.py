#!/usr/bin/env python3
"""Stage 7 — Locked held-out participant benchmark of compact multiscale PSC-SD representations (locked_benchmark_v01).

A locked held-out participant evaluation within HBN (not external dataset validation; the reserve has disclosed
historical preprocessing and non-predictive methodological pilot exposure — audit job 10184263).

Phases (strictly sequential, each gated on the previous):
  A  freeze      source/audit checksum verification, cohorts (121 primary; 108 and 107 descriptive), approved
                 methodology freeze + protocol written and SHA-256 recorded.                        No reserve images.
  B  fit         Stage 5B representations of the fixed 449 development participants (verified Stage 5B/2A code,
                 unmodified); implementation verified against saved Stage 5B fixed-capacity / corrected A4 outer-fold
                 logits; exactly seven final models fitted on all 449 (voxel PCA k=64 + L2 logistic C=10 for G0, G0m,
                 G4, G8(=B), G12, D8; corrected A4 L2 logistic C=1); consolidated artifacts checksummed.  No reserve images.
  C  predict     frozen technical eligibility, reserve representations, frozen-model application; predictions written
                 and checksummed BEFORE any scoring.
  D  evaluate    prespecified statistics from the written prediction file only; descriptive sensitivity cohorts,
                 site, threshold, compactness, development comparison, figures, independent recalculation, report.

SMOKE=1: development-only. Phase C uses the outer-fold-1 models on the outer-fold-1 held-out DEVELOPMENT participants
(pseudo-benchmark); the reserve gate refuses any reserve access. No inner CV, no grid, no outcome values.
"""
import argparse
import datetime
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback
import warnings

SMOKE = os.environ.get("SMOKE", "0") not in ("", "0")
os.environ["SMOKE"] = "0"          # Stage 5A/5B modules read SMOKE at import: always their full (non-smoke) constants

import numpy as np                 # noqa: E402
import pandas as pd                # noqa: E402

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
T0 = time.time()
ROOT = Path(os.environ.get("ROOT", "/scratch/taosif/HBN_FMRI"))
A = ROOT / "analysis/multiscale_information_preservation"
STAGE7 = A / "stage_7_integrated_evaluation"
HERE = Path(__file__).resolve()
sys.path.insert(0, str(A / "stage_5_condition_information/scripts"))
sys.path.insert(0, str(A / "stage_2_reliability/scripts"))
sys.path.insert(0, str(A / "shared"))
import condition_information as ci              # noqa: E402  Stage 5A (unmodified)
import multiscale_condition_information as msi  # noqa: E402  Stage 5B (unmodified)
import reconfiguration_feasibility as feas      # noqa: E402  Stage 2A mask-aware Gaussian (unmodified)
import atlas_indexing as ai                     # noqa: E402  shared verified atlas indexing

EXPERIMENT = "locked_benchmark_v01"
JOB = os.environ.get("SLURM_JOB_ID", "local")
RESUME = os.environ.get("RESUME", "")
DEST = Path(os.environ.get("DEST", STAGE7 / "results" / (EXPERIMENT + ("_smoke" if SMOKE else "")) / (RESUME or JOB)))
S7A = STAGE7 / "results/integrated_development_evaluation_v01/10111715"
AUDIT = STAGE7 / "results/benchmark_independence_audit_v01/10184263"
S5B = A / "stage_5_condition_information/results/multiscale_condition_information_v01/9852405"
S2B = A / "stage_2_reliability/results/multiscale_reliability_confirmation_v01/9868863"
COR = A / "stage_5_condition_information/results/atlas_orientation_correction_v01/9894342"
SPLIT = ROOT / "metadata/stage4_predictive_benchmark_v01.json"
S5B_IMPL_SHA = "337ae90f19ef0ec9417eddf998ab87b2a0d06675f8f604bc35ec2010bdc91326"   # 9852405 state.json
S5A_IMPL_SHA = "8e7b53d23729361cd43cd2c780bc13e245ba9274c376431ff1d81faf25ae0a5b"
AUDIT_MANIFEST_SHA = "e389c4cf8167fab572fb5f30843906bba848f6d21c65d74dd3221f92121354e2"
IDS = dict(r121="5992b548f95dada9df9ca28fb9885afc2346999cb3e94f8756f11b58ba462d36",
           i108="47f8addef658f2d800013dc8a1d5c9693474ae29216b54b7460326f56fa04c89",
           s107="d4b902ce21b93fce4b415a403dba2edb2bb8dcc207d125a4b3b113af3e4e5d3d",
           d449="d86a97db2db0324355a2df68dd704cf525d548c43cb903dc3e9b9942ed7ec800")

REPS = ["G0", "G0m", "G4", "G8", "G12", "D8", "A4"]
VOX = REPS[:6]
NATIVE = ["G0", "G0m", "G4", "G8", "G12"]
LABEL = {"G8": "G8/B"}
K, C_VOX, C_A4 = 64, 10.0, 1.0
BENCH_SEED = ci.SEED + 7000        # 20268208 — frozen in Phase A before any reserve image access
N_BOOT, MARGIN, ALPHA, FAMILY = 20000, 0.03, 0.05, 3
QADJ = ALPHA / FAMILY
PRIMARY = [("D8", "G0m"), ("G12", "G0m"), ("D8", "G12")]
DESCRIPTIVE = [("G0", "G0m"), ("G4", "G0m"), ("G8", "G0m"), ("A4", "G0"), ("A4", "D8"), ("A4", "G12")]
COHORTS = ["primary_121", "isc_108", "strict_107"]
COHORT_LABEL = {"primary_121": "primary 121 (inferential)", "isc_108": "ISC-admitted 108 (descriptive, nested)",
                "strict_107": "no identified pilot exposure 107 (descriptive, nested)"}
COL = {"G0": "#5f5f5f", "G0m": "#5f5f5f", "G4": "#257de0", "G8": "#257de0", "G12": "#257de0", "D8": "#f47230",
       "A4": "#6a4ce2"}
MARK = {"G0": "o", "G0m": "s", "G4": "o", "G8": "s", "G12": "D", "D8": "D", "A4": "^"}
APPLY_TOL, FIT_TOL, A4_TOL = 1e-4, 1e-9, 1e-8
SHAPE = ci.SHAPE
D8_SHAPE = tuple(int(np.ceil(x / 4)) for x in SHAPE)
log = lambda *a: print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)
require = ci.require
sha = ci.sha


def roster_sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def tsv(df, name, **kw):
    df.to_csv(DEST / name, sep="\t", index=False, **kw)
    return DEST / name


def wtext(name, text):
    (DEST / name).write_text(text)
    return DEST / name


def jdump(name, obj):
    (DEST / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")
    return DEST / name


V = []


def check(name, ok, detail="", group=""):
    V.append(dict(group=group, check=name, status="PASS" if ok else "FAIL", detail=str(detail)))
    log(("PASS " if ok else "FAIL ") + name, str(detail)[:200])
    return ok


def flatF(a):
    return a.reshape(-1, order="F")


# ============================================================================ image workers (Stage 5B derive, unmodified)
_W = {}


def load_derive(pid, out_sha):
    """Load one participant's production maps, apply frozen technical checks, derive all Stage 5B representations."""
    fl = {}
    mimg, hm = ci.load_nii(ci.PROD / pid / "shared_mask.nii.gz")
    mask = np.asarray(mimg.dataobj) > 0
    vols, ok_sha, geo = [], hm == out_sha["shared_mask.nii.gz"], True
    aff = np.asarray(_W["affine"])
    geo &= mimg.shape == SHAPE and np.allclose(mimg.affine, aff, atol=1e-4) and np.allclose(mimg.header.get_zooms()[:3], 2.0)
    for c in ("rest", "movie"):
        img, h = ci.load_nii(ci.PROD / pid / f"{c}_sd.nii.gz")
        ok_sha &= h == out_sha[f"{c}_sd.nii.gz"]
        geo &= img.shape == SHAPE and np.allclose(img.affine, aff, atol=1e-4) and np.allclose(img.header.get_zooms()[:3], 2.0)
        vols.append(np.asarray(img.dataobj, dtype=np.float32))
    fl["sha_ok"], fl["geometry_ok"] = bool(ok_sha), bool(geo)
    if not geo:
        return None, fl
    fl["finite_positive_ok"] = bool(all(np.all(np.isfinite(v[mask])) and np.all(v[mask] > 0) for v in vols))
    fl["zero_outside_ok"] = bool(all(np.all(v[~mask] == 0) for v in vols))
    rep, C, valid, G = msi.derive(vols[0], vols[1], mask)
    fl["paired_support_ok"] = bool(all(np.array_equal(np.isfinite(rep[r][0]), np.isfinite(rep[r][1])) for r in VOX))
    allvalid = mask.copy()
    for va in valid.values():
        allvalid &= va
    fl["common_support_is_intersection_all_scales"] = bool(np.array_equal(C, allvalid) and set(valid) == set(msi.FWHMS))
    fl["d8_shape_ok"] = rep["D8"][0].shape == D8_SHAPE
    fl["d8_equals_g12_sampled"] = bool(all(np.array_equal(rep["D8"][c][np.isfinite(rep["D8"][c])],
                                                          G["G12"][c][::4, ::4, ::4][np.isfinite(rep["D8"][c])]) for c in (0, 1)))
    fl["n_mask"], fl["n_C"], fl["n_D8"] = int(mask.sum()), int(C.sum()), int(C[::4, ::4, ::4].sum())
    fl["n_valid"] = {g: int(v.sum()) for g, v in valid.items()}
    fl["support_nonempty_ok"] = fl["n_C"] > 0 and fl["n_D8"] > 0
    return (rep, C, mask), fl


def a4_features(pid, out_sha):
    r = ci.w_load((pid, out_sha))           # Stage 5A loader with corrected (F-order) region indices
    require("error" not in r, f"A4 loader failed {pid}: {r.get('error', '')}")
    return r["rest_region"], r["movie_region"], r["flags"]


def w_init_train(paths, shapes, U, Us8, ric, sizes, affine):
    import nibabel  # noqa: F401
    _W["mm"] = {r: np.memmap(paths[r], dtype=np.float32, mode="r+", shape=shapes[r]) for r in paths}
    _W["U"], _W["Us8"], _W["affine"] = U, Us8, affine
    ci.w_init(ric, sizes, affine)


def w_train(args):
    i, pid, out_sha = args
    try:
        res, fl = load_derive(pid, out_sha)
        require(res is not None, f"{pid}: geometry")
        rep, C, mask = res
        U, mm = _W["U"], _W["mm"]
        pos_full = np.searchsorted(U, np.flatnonzero(flatF(mask)))
        pos_C = np.searchsorted(U, np.flatnonzero(flatF(C)))
        for r in NATIVE:
            pos, sel = (pos_full, flatF(mask)) if r == "G0" else (pos_C, flatF(C))
            for c in (0, 1):
                mm[r][2 * i + c, pos] = flatF(rep[r][c])[sel].astype(np.float32)
        Cs = flatF(C[::4, ::4, ::4])
        p8 = np.searchsorted(_W["Us8"], np.flatnonzero(Cs))
        for c in (0, 1):
            mm["D8"][2 * i + c, p8] = flatF(rep["D8"][c])[Cs].astype(np.float32)
        rr, rm, f5 = a4_features(pid, out_sha)
        return dict(i=i, pid=pid, flags=fl, a4=(rr, rm), a4_flags=f5)
    except Exception:
        return dict(i=i, pid=pid, error=traceback.format_exc())


def w_init_extract(supports, ric, sizes, affine):
    import nibabel  # noqa: F401
    _W["S"], _W["affine"] = supports, affine
    ci.w_init(ric, sizes, affine)


def w_extract(pid):
    """Benchmark-path extraction from production files: record + technical eligibility + model-support vectors."""
    out = dict(pid=pid, flags={})
    fl = out["flags"]
    try:
        rp = ci.PROD / pid / "processing_record.json"
        files = [ci.PROD / pid / f for f in ("rest_sd.nii.gz", "movie_sd.nii.gz", "shared_mask.nii.gz")]
        fl["record_ok"] = False
        if rp.is_file():
            rec = json.loads(rp.read_text())
            fl["record_ok"] = rec.get("status") == "COMPLETE" and rec.get("scientific_inclusion") == "INCLUDE_PAIRED"
        fl["files_ok"] = all(f.is_file() for f in files)
        if not (fl["record_ok"] and fl["files_ok"]):
            return out
        out_sha = rec["output_sha256"]
        res, f2 = load_derive(pid, out_sha)
        fl.update(f2)
        if res is None:
            return out
        rep, C, mask = res
        S = _W["S"]
        vec = {}
        for r in VOX:
            vec[r] = np.stack([flatF(rep[r][c])[S[r]].astype(np.float32) for c in (0, 1)])
        out["vec"] = vec
        out["support_present"] = {r: float(np.isfinite(vec[r][0]).mean()) for r in VOX}
        rr, rm, f5 = a4_features(pid, out_sha)
        out["a4"] = np.stack([rr, rm])
        fl["a4_sha_ok"] = bool(f5["sha_mask"] and f5["sha_rest"] and f5["sha_movie"])
        fl["a4_regions_eligible"] = int(np.isfinite(rr[:63]).sum())
        return out
    except Exception:
        out["error"] = traceback.format_exc()
        return out


# ============================================================================ model fitting / application
def fit_voxel(X, rows_tr, kmax=K):
    """Exact mirror of Stage 5A voxel_pca (training part) + std_scores + fit_lr(C=10), returning frozen parameters."""
    ptr = rows_tr[0::2] // 2
    VP = ~np.isnan(X[2 * ptr])
    S = np.flatnonzero(VP.mean(0) >= ci.VOX_COVERAGE)
    Xtr = X[np.ix_(rows_tr, S)]
    miss = float(np.isnan(Xtr).mean())
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isnan(mu), 0, mu).astype(np.float32)
    Xtr -= mu
    np.nan_to_num(Xtr, copy=False)
    G = (Xtr @ Xtr.T).astype(np.float64)
    w, U = np.linalg.eigh(G)
    k = min(kmax, int((w > 1e-9 * w.max()).sum()))
    w, U = w[::-1][:k], U[:, ::-1][:, :k]
    sgn = np.sign(U[np.abs(U).argmax(0), np.arange(k)])
    U *= sgn
    Vc = (Xtr.T @ (U / np.sqrt(w)).astype(np.float32))
    Str = U * np.sqrt(w)
    evr = (w / np.trace(G)).tolist()
    smu, ssd = Str.mean(0), Str.std(0)
    ssd = np.where(ssd > 1e-12, ssd, 1)
    Z = (Str - smu) / ssd
    y = np.tile([0, 1], len(rows_tr) // 2)
    m, conv = ci.fit_lr(Z[:, :K], y, C_VOX)
    P = dict(S=S.astype(np.int64), mu=mu, V=Vc, smu=smu, ssd=ssd, coef=m.coef_.astype(np.float64),
             intercept=m.intercept_.astype(np.float64), k=np.int64(k))
    info = dict(support_voxels=int(S.size), components=k, train_missing_fraction=miss, explained_variance_sum=float(sum(evr)),
                converged=bool(conv), train_logit=m.decision_function(Z[:, :K]), sk_vs_manual=float(np.abs(
                    m.decision_function(Z[:, :K]) - (Z[:, :K] @ P["coef"].T + P["intercept"]).ravel()).max()))
    return P, info


def apply_voxel(P, Xte):
    """Frozen application: float32 centering with the training mean, zero (= training-mean) imputation, projection."""
    Xte = np.array(Xte, dtype=np.float32, copy=True)
    Xte -= P["mu"]
    np.nan_to_num(Xte, copy=False)
    Ste = (Xte @ P["V"]).astype(np.float64)
    Z = (Ste - P["smu"]) / P["ssd"]
    return (Z[:, :K] @ P["coef"].T + P["intercept"]).ravel()


def fit_a4(Ttr):
    """Exact mirror of Stage 5A prep_tab (training part) + fit_lr(C=1)."""
    med = np.nanmedian(np.where(np.isfinite(Ttr), Ttr, np.nan), axis=0)
    med = np.where(np.isnan(med), 0, med)
    Tf = np.where(np.isfinite(Ttr), Ttr, med)
    mu, sd = Tf.mean(0), Tf.std(0)
    keep = sd > 1e-12
    Z = (Tf[:, keep] - mu[keep]) / sd[keep]
    y = np.tile([0, 1], len(Ttr) // 2)
    m, conv = ci.fit_lr(Z, y, C_A4)
    P = dict(median=med, mu=mu, sd=sd, keep=keep, coef=m.coef_.astype(np.float64), intercept=m.intercept_.astype(np.float64))
    return P, dict(features_kept=int(keep.sum()), features_input=int(Ttr.shape[1]), converged=bool(conv),
                   train_logit=m.decision_function(Z))


def apply_a4(P, Tte):
    Tf = np.where(np.isfinite(Tte), Tte, P["median"])
    Z = (Tf[:, P["keep"]] - P["mu"][P["keep"]]) / P["sd"][P["keep"]]
    return (Z @ P["coef"].T + P["intercept"]).ravel()


def save_models(path, models):
    arrays = {f"{r}__{k}": v for r, P in models.items() for k, v in P.items()}
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_models(path):
    with np.load(path, allow_pickle=False) as f:
        out = {}
        for k in f.files:
            r, n = k.split("__", 1)
            out.setdefault(r, {})[n] = f[k]
    return out


# ============================================================================ state, gates
def check_resume(state, impl_sha, cfg_sha):
    require(state["implementation_sha256"] == impl_sha, "implementation changed since the interrupted run; a defect "
            "must be documented and reviewed before any rerun (no automatic resume)")
    require(state["config_sha256"] == cfg_sha, "configuration changed since the interrupted run")


def gate_reserve(state, smoke):
    """The ONLY path to reserve identifiers for image access."""
    require(not smoke, "SMOKE mode: reserve access forbidden")
    require(state.get("phase_A") == "PASS" and state.get("phase_B") == "PASS", "Phases A and B must PASS first")
    require(sha(DEST / "approved_methodology_freeze.json") == state["freeze_sha256"], "freeze checksum changed")
    require(sha(DEST / "final_models.npz") == state["models_sha256"], "model artifact checksum changed")
    require(sha(DEST / "final_model_registry.json") == state["registry_sha256"], "model registry checksum changed")
    mem = pd.read_csv(DEST / "sensitivity_cohort_membership.tsv", sep="\t")
    require(sha(DEST / "sensitivity_cohort_membership.tsv") == state["membership_sha256"], "frozen membership changed")
    ids = mem[mem.primary_121].participant_id.tolist()
    require(len(ids) == 121 and roster_sha(ids) == IDS["r121"], "frozen 121 reserve")
    return ids


def phase_checksum(phase, files):
    p = DEST / "phase_checksums.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[phase] = dict(sequence=1 + max([v.get("sequence", 0) for v in d.values()] + [0]),
                    recorded=datetime.datetime.now().isoformat(timespec="microseconds"),
                    files={Path(f).name: sha(f) for f in files})
    p.write_text(json.dumps(d, indent=2) + "\n")


# ============================================================================ statistics
def q(a, p):
    return float(np.quantile(a, p, method="linear"))


def corr_of(z):
    m = z[1::2] - z[0::2]
    return (m > 0) + 0.5 * (m == 0)


def image_boot(z, Cm):
    pm, pr = (z[1::2] >= 0).astype(float), (z[0::2] >= 0).astype(float)     # p >= 0.5  <=>  logit >= 0
    S = Cm.sum(1).astype(float)
    sens, spec = Cm @ pm / S, Cm @ (1 - pr) / S
    return dict(sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2)


def rep_metrics(z, Cm):
    y = np.tile([0, 1], len(z) // 2)
    pm, im = ci.paired_metrics(z), ci.image_metrics(y, z)
    b, ib = ci.boot_stats(z, Cm), image_boot(z, Cm)
    m = z[1::2] - z[0::2]
    pred = (z >= 0).astype(int)
    row = dict(n_participants=pm["n_participants"], paired_ordering_accuracy=pm["paired_ordering_accuracy"],
               paired_accuracy_ci95_low=q(b["paired_ordering_accuracy"], .025), paired_accuracy_ci95_high=q(b["paired_ordering_accuracy"], .975),
               ranking_loss=pm["ranking_loss"], ranking_loss_ci95_low=q(b["ranking_loss"], .025), ranking_loss_ci95_high=q(b["ranking_loss"], .975),
               auroc=im["auroc"], auroc_ci95_low=q(b["auroc"], .025), auroc_ci95_high=q(b["auroc"], .975),
               balanced_accuracy=im["balanced_accuracy"], balanced_accuracy_ci95_low=q(ib["balanced_accuracy"], .025),
               balanced_accuracy_ci95_high=q(ib["balanced_accuracy"], .975), image_accuracy=im["accuracy"],
               sensitivity=im["sensitivity"], sensitivity_ci95_low=q(ib["sensitivity"], .025), sensitivity_ci95_high=q(ib["sensitivity"], .975),
               specificity=im["specificity"], specificity_ci95_low=q(ib["specificity"], .025), specificity_ci95_high=q(ib["specificity"], .975),
               proportion_predicted_movie=float(pred.mean()), proportion_predicted_rest=float(1 - pred.mean()),
               median_paired_margin=float(np.median(m)), margin_q05=float(np.percentile(m, 5)), margin_q25=float(np.percentile(m, 25)),
               margin_q75=float(np.percentile(m, 75)), margin_q95=float(np.percentile(m, 95)), tied_pairs=int((m == 0).sum()),
               log_loss=im["log_loss"], brier=im["brier"])
    return row, b


def discordance(zp, zr):
    cp, cr = corr_of(zp), corr_of(zr)
    return dict(both_correct=int(((cp == 1) & (cr == 1)).sum()), both_incorrect=int(((cp == 0) & (cr == 0)).sum()),
                processed_better=int((cp > cr).sum()), reference_better=int((cp < cr).sum()),
                discordant_participants=int((cp != cr).sum()), ties_processed=int((cp == 0.5).sum()),
                ties_reference=int((cr == 0.5).sum()))


def contrast(proc, ref, Z, BS, sites, inferential):
    dd = BS[proc]["paired_ordering_accuracy"] - BS[ref]["paired_ordering_accuracy"]
    pa, ra = float(corr_of(Z[proc]).mean()), float(corr_of(Z[ref]).mean())
    lo_adj, hi_adj = q(dd, QADJ), q(dd, 1 - QADJ)
    dis = discordance(Z[proc], Z[ref])
    row = dict(contrast=f"{proc}-{ref}", processed=proc, reference=ref, n_common=int(len(Z[proc]) // 2),
               reference_paired_accuracy=ra, processed_paired_accuracy=pa, difference=pa - ra,
               ci95_two_sided_low=q(dd, .025), ci95_two_sided_high=q(dd, .975), one_sided_95_lower=q(dd, .05),
               bonferroni3_one_sided_lower=lo_adj, bonferroni3_one_sided_upper_companion=hi_adj, margin=MARGIN,
               bootstrap_sd=float(dd.std()), bootstrap_degenerate=bool(dd.std() == 0), **dis)
    cp, cr = corr_of(Z[proc]), corr_of(Z[ref])
    row["site_differences"] = json.dumps({s: dict(n=int((sites == s).sum()), difference=float(cp[sites == s].mean() - cr[sites == s].mean()))
                                          for s in sorted(set(sites))})
    if inferential:
        row["decision"] = msi.ni_status(lo_adj, MARGIN)
        row["interpretation"] = ("noninferiority established (adjusted lower bound > -0.03)" if lo_adj > -MARGIN else
                                 "evidence consistent with material inferiority (adjusted upper companion bound < -0.03)"
                                 if hi_adj < -MARGIN else "inconclusive: insufficient precision to establish noninferiority")
        row["few_discordant_flag"] = dis["discordant_participants"] < 10
    else:
        row["decision"] = "descriptive (no confirmatory decision)"
    return row


# ============================================================================ synthetic / structural tests (§23)
def synthetic_tests(state_tmp):
    g = "synthetic"
    z = np.array([0., 0., -1., 1., 2., 1.])
    check("tie handling: equal Rest/Movie scores contribute 0.5", abs(msi.paired_acc(z) - 0.5) < 1e-15 and
          corr_of(z).tolist() == [0.5, 1.0, 0.0], corr_of(z).tolist(), g)
    check("strict NI boundary: lower = -0.03 does not pass; -0.0299 passes",
          msi.ni_status(-0.03, MARGIN) != "PASS" and msi.ni_status(-0.0299, MARGIN) == "PASS", "", g)
    sites = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 2)
    Cm = ci.boot_counts(sites, 500, 7)
    check("site-stratified bootstrap preserves per-site sample sizes in every replicate",
          all((Cm[:, sites == s].sum(1) == (sites == s).sum()).all() for s in "abc"), "", g)
    rng = np.random.default_rng(3)
    zz = rng.normal(size=20)
    acc_ci = Cm @ corr_of(zz) / Cm.sum(1)
    check("independent bootstrap re-implementation equals ci.boot_counts stream",
          np.allclose(indep_boot_acc(corr_of(zz), sites, 500, 7), acc_ci, atol=1e-12), "", g)
    mask = np.zeros((20, 24, 20), bool); mask[3:17, 4:20, 3:17] = True
    vol = np.where(mask, 2.5, 0.).astype(np.float32)
    sm, va = feas.smooth(vol.astype(np.float64), mask, 8.0)
    check("mask-normalized Gaussian: constant image preserved on valid voxels; valid within mask; truncate 4, min mass 0.5",
          np.allclose(sm[va], 2.5) and not (va & ~mask).any() and feas.TRUNCATE == 4.0 and feas.MIN_MASS == 0.5, "", g)
    r1 = (rng.random((20, 24, 20)) + 0.5).astype(np.float32) * mask
    r2 = (rng.random((20, 24, 20)) + 0.5).astype(np.float32) * mask
    rep, C, valid, G = msi.derive(r1, r2, mask)
    inter = mask.copy()
    for v in valid.values():
        inter &= v
    check("common support = shared mask AND kernel-mass validity at ALL Stage 5B scales (2,4,6,8,9,12 mm)",
          np.array_equal(C, inter) and sorted(valid) == sorted(msi.FWHMS) and np.array_equal(np.isfinite(rep["G0m"][0]), C), "", g)
    check("D8 = G12 sampled at stride 4, origin (0,0,0); exact equality at retained points",
          all(np.array_equal(rep["D8"][c][np.isfinite(rep["D8"][c])], G["G12"][c][::4, ::4, ::4][np.isfinite(rep["D8"][c])])
              for c in (0, 1)) and msi.DOWN["D8"] == (4, "G12"), "", g)
    aff = np.array([[2., 0, 0, -90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]])
    t_aff = aff @ np.diag([4, 4, 4, 1])
    check("D8 frozen geometry: 23x28x23 = 14,812 voxels; affine A·diag(4,4,4,1) (8 mm, same origin); 902629/14812 = 60.94",
          D8_SHAPE == (23, 28, 23) and int(np.prod(D8_SHAPE)) == 14812 and np.allclose(t_aff[:3, 3], aff[:3, 3])
          and np.allclose(np.diag(t_aff)[:3], 8) and abs(902629 / 14812 - 60.94) < 0.005, f"{902629 / 14812:.4f}", g)
    st = ai.self_test()
    check("shared atlas_indexing self-test (incl. deliberate wrong-order configuration detected)", all(ok for _, ok, _ in st), len(st), g)
    # voxel model: training-only and exact mirror of ci.voxel_pca
    n = 30
    X = rng.normal(size=(2 * n, 400)).astype(np.float32) + 3
    X[rng.random(X.shape) < 0.03] = np.nan
    X[:, :10] = np.nan; X[:4, 10:20] = np.nan
    tr = np.arange(20); te = np.arange(20, 30)
    rows = lambda p: np.column_stack([2 * p, 2 * p + 1]).ravel()
    P, info = fit_voxel(X, rows(tr), kmax=K)
    X2 = X.copy(); X2[rows(te)] = rng.normal(size=(2 * len(te), 400)) * 100
    P2, _ = fit_voxel(X2, rows(tr), kmax=K)
    check("training-only eligibility / imputation / PCA / scaling: parameters invariant to held-out rows",
          all(np.array_equal(P[k], P2[k]) for k in P), "", g)
    VP = ~np.isnan(X[0::2])
    Str, Ste, inf0 = ci.voxel_pca(X, VP, dict(tr=tr, te=te), rows(tr), rows(te), None, None, min(K, 2 * len(tr) - 2))
    Ztr, Zte = ci.std_scores(Str, Ste)
    m0, _ = ci.fit_lr(Ztr[:, :K], np.tile([0, 1], len(tr)), C_VOX)
    ref = m0.decision_function(Zte[:, :K])
    P3, _ = fit_voxel(X, rows(tr), kmax=min(K, 2 * len(tr) - 2))
    check("fit_voxel/apply_voxel reproduce ci.voxel_pca + std_scores + fit_lr(C=10) exactly",
          np.abs(apply_voxel(P3, X[np.ix_(rows(te), P3["S"])]) - ref).max() < 1e-9 and np.array_equal(P3["S"], np.flatnonzero(
              VP[tr].mean(0) >= ci.VOX_COVERAGE)), f"{np.abs(apply_voxel(P3, X[np.ix_(rows(te), P3['S'])]) - ref).max():.2e}", g)
    xn = np.full((2, P3["S"].size), np.nan, np.float32)
    zc = (np.zeros((2, P3["V"].shape[1])) - P3["smu"]) / P3["ssd"]
    check("missing held-out voxels imputed with the training mean (centred value 0)",
          np.allclose(apply_voxel(P3, xn), (zc[:, :K] @ P3["coef"].T + P3["intercept"]).ravel()), "", g)
    T = rng.normal(size=(2 * n, 126)); T[rng.random(T.shape) < 0.05] = np.nan; T[:, 5] = 1.0
    PA, _ = fit_a4(T[rows(tr)])
    Ztr_, Zte_, _ = ci.prep_tab(T[rows(tr)], T[rows(te)])
    mA, _ = ci.fit_lr(Ztr_, np.tile([0, 1], len(tr)), C_A4)
    check("fit_a4/apply_a4 reproduce ci.prep_tab + fit_lr(C=1) exactly (training-only median imputation, scaling, SD>1e-12)",
          np.abs(apply_a4(PA, T[rows(te)]) - mA.decision_function(Zte_)).max() < 1e-10, "", g)
    check("fixed hyperparameters: PCA k=64, voxel C=10, A4 C=1; no grid", (K, C_VOX, C_A4) == (64, 10.0, 1.0), "", g)
    check("prediction pairing: rows 2i = Rest (label 0), 2i+1 = Movie (label 1)",
          np.tile([0, 1], 3).tolist() == [0, 1, 0, 1, 0, 1], "", g)
    blocked = False
    try:
        gate_reserve(dict(phase_A="PASS", phase_B="PASS", freeze_sha256="x"), smoke=True)
    except RuntimeError:
        blocked = True
    blocked2 = False
    try:
        gate_reserve(dict(phase_A="PASS", phase_B="FAIL", freeze_sha256="x"), smoke=False)
    except RuntimeError:
        blocked2 = True
    check("freeze enforcement: reserve gate refuses in SMOKE mode and before Phases A/B pass", blocked and blocked2, "", g)
    r1_ = False
    try:
        check_resume(dict(implementation_sha256="a", config_sha256="b"), "c", "b")
    except RuntimeError:
        r1_ = True
    check("resume safeguard: implementation/config change blocks automatic resume", r1_, "", g)


def indep_boot_acc(corr, sites, B, seed):
    """Independent implementation of the site-stratified participant bootstrap (direct index draws, no np.add.at)."""
    rng = np.random.default_rng(seed)
    tot, n = np.zeros(B), 0
    for s in np.unique(sites):
        ix = np.flatnonzero(sites == s)
        d = rng.integers(0, ix.size, size=(B, ix.size))
        tot += corr[ix[d]].sum(1)
        n += ix.size
    return tot / n


# ============================================================================ Phase A
def phase_a(state):
    g = "A"
    log("PHASE A — freeze (no reserve images)")
    check("Stage 5A / 5B implementation files unchanged since authoritative runs",
          sha(Path(ci.__file__)) == S5A_IMPL_SHA and sha(Path(msi.__file__)) == S5B_IMPL_SHA, "", g)
    am = json.loads((AUDIT / "audit_manifest.json").read_text())
    bad = [k for k, h in am["outputs"].items() if sha(AUDIT / k) != h]
    check("independence audit 10184263 preserved: manifest checksum and all output checksums",
          sha(AUDIT / "audit_manifest.json") == AUDIT_MANIFEST_SHA and not bad, f"changed {bad}", g)
    reg = pd.read_csv(S7A / "authoritative_source_registry.tsv", sep="\t", dtype=str)
    chg = [r.source_id for r in reg.itertuples() if isinstance(r.sha256, str) and len(r.sha256) == 64
           and sha(ROOT / r.path) != r.sha256]
    check("Stage 7A source registry: 66 checksums unchanged (bootstrap reproduction not repeated)", len(reg) == 66 and not chg, chg, g)
    rep = pd.read_csv(AUDIT / "development_classification_reproduction.tsv", sep="\t")
    check("accepted historical reproduction: 21/21 classifications, 0 decision mismatches (seed 20266208; 7A seed 7202612)",
          len(rep) == 21 and rep.decision_match.all() and rep.numeric_match.all(), "", g)
    src = reg.assign(verification_this_job=["MATCH" if r.source_id not in chg else "CHANGED" for r in reg.itertuples()])
    tsv(src, "authoritative_source_registry.tsv")
    # cohorts
    split = json.loads(SPLIT.read_text())
    pid = lambda e: e["id"] if isinstance(e, dict) else e
    res = {pid(e): e.get("site") for e in split["reserve"]}
    plan = json.loads(ci.ISC_PLAN.read_text())
    isc = {k for k, v in plan["subjects"].items() if v.get("eligible") and v.get("group") == "benchmark_reserve"}
    ex = pd.read_csv(AUDIT / "participant_exposure.tsv", sep="\t")
    s107 = set(ex[ex.strict_unexposed_subset].participant_id)
    exposed = set(ex[~ex.strict_unexposed_subset].participant_id)
    listing = set(ex[ex.listing_only].participant_id)
    r449 = pd.read_csv(ci.COHORT, sep="\t").sort_values("participant_id").reset_index(drop=True)
    dev488 = {pid(e) for e in split["development"]}
    counts = dict(primary=len(res), exposed=len(exposed), strict=len(s107), isc=len(isc), strict_and_isc=len(s107 & isc),
                  exposed_in_isc=len(exposed & isc))
    check("cohort counts: 121 / 14 exposed / 107 / 108 / 107∩108 = 99 / exposed∩108 = 9",
          counts == dict(primary=121, exposed=14, strict=107, isc=108, strict_and_isc=99, exposed_in_isc=9), counts, g)
    check("roster checksums: 121, 108, 107, 449", roster_sha(res) == IDS["r121"] and roster_sha(isc) == IDS["i108"]
          and roster_sha(s107) == IDS["s107"] and roster_sha(r449.participant_id) == IDS["d449"], "", g)
    check("nesting and separation: 108 ⊂ 121, 107 ⊂ 121, exposure table = 121; no overlap with 449 or 488",
          isc <= set(res) and s107 <= set(res) and set(ex.participant_id) == set(res) and not (set(res) & set(r449.participant_id))
          and not (set(res) & dev488), "", g)
    check("two listing-only participants retained in the 107 (never processed)", listing <= s107 and len(listing) == 2, sorted(listing), g)
    sites = pd.Series(res).value_counts().to_dict()
    check("reserve sites RU 67 / CBIC 50 / CUNY 4; CUNY absent from the 449 training cohort",
          sites == {"HBNsiteRU": 67, "HBNsiteCBIC": 50, "HBNsiteCUNY": 4} and "HBNsiteCUNY" not in set(r449.site), sites, g)
    exi = ex.set_index("participant_id")
    mem = pd.DataFrame(dict(participant_id=sorted(res)))
    mem["site"] = mem.participant_id.map(res)
    mem["primary_121"] = True
    mem["isc_108"] = mem.participant_id.isin(isc)
    mem["strict_107"] = mem.participant_id.isin(s107)
    mem["pilot_exposed"] = mem.participant_id.isin(exposed)
    mem["listing_only"] = mem.participant_id.isin(listing)
    mem["exposure_tier"] = mem.participant_id.map(exi.exposure_tier)
    mem["note"] = np.where(mem.pilot_exposed, "historical pre-split pilot exposure (non-predictive)",
                           "no identified prior methodological pilot exposure; routine preprocessing and QC")
    tsv(mem, "sensitivity_cohort_membership.tsv")
    tr = r449[["participant_id", "site"]].assign(role="final-model training (all 449)")
    tsv(tr, "training_roster.tsv")
    tsv(mem[["participant_id", "site", "isc_108", "strict_107"]].assign(role="locked benchmark (primary 121)"), "benchmark_roster.tsv")
    # independence documents (accepted audit; amended terminology)
    at = pd.read_csv(AUDIT / "benchmark_independence_audit.tsv", sep="\t")
    cat = {"Model training": "current predictive model training", "Hyperparameter optimization": "current predictive model training",
           "PCA fitting": "current predictive model training", "Feature eligibility / spatial support": "current predictive model training",
           "Imputation and scaling": "current predictive model training", "Classifier calibration": "current predictive model training",
           "Threshold selection": "current predictive model training",
           "Representation selection (G12/D8 candidates; PSC-SD retained)": "historical non-predictive representation selection; current representation-scale selection",
           "Gaussian-scale selection": "current representation-scale selection", "Downsampling-grid selection": "current representation-scale selection",
           "Anatomical feature selection": "current predictive model training", "Development-cohort eligibility": "current predictive model training",
           "Preprocessing parameters (motion policy, intensity and zero-occupancy screens)": "historical technical preprocessing-rule development",
           "Technical boundary diagnostics": "historical technical preprocessing-rule development",
           "Cohort-level preprocessing incorporating reserve into development representations": "routine production preprocessing",
           "ISC computation": "routine production preprocessing", "Predictive evaluation": "predictive evaluation",
           "External project metadata": "outside scope (external project)"}
    at["final_category"] = at.component.map(cat)
    at.loc[at.component.str.startswith("Representation selection"), "verdict"] = (
        "disclosed: rejecting alternative PSC-SD variants was a historical non-predictive methodological selection decision "
        "(11 reserve participants); it used no condition-classification performance; current Stage 5B scales and classifier "
        "settings were selected on the 449 only")
    at["source"] = "audit job 10184263 (accepted); terminology amended per Stage 7 approval"
    tsv(at, "benchmark_independence_audit.tsv")
    wtext("benchmark_independence_audit.md", INDEP_MD.format(audit=AUDIT.relative_to(ROOT), msha=AUDIT_MANIFEST_SHA,
                                                             osha=sha(AUDIT / "benchmark_independence_audit.md")))
    wtext("benchmark_precision_limitations.md", precision_md())
    # freeze
    impl = {"locked_benchmark.py": sha(HERE), "condition_information.py (5A)": sha(Path(ci.__file__)),
            "multiscale_condition_information.py (5B)": sha(Path(msi.__file__)),
            "reconfiguration_feasibility.py (2A Gaussian)": sha(Path(feas.__file__)), "atlas_indexing.py": sha(Path(ai.__file__))}
    slurm = STAGE7 / "slurms/locked_benchmark.slurm"
    if slurm.exists():
        impl["locked_benchmark.slurm"] = sha(slurm)
    freeze = dict(
        status="APPROVED — user authorization (Stage 7 locked benchmark, amended 2026-12-12)",
        frozen_at=datetime.datetime.now().isoformat(timespec="seconds"), job=JOB, smoke=SMOKE,
        supersedes_status_of=dict(proposed_freeze=str((S7A / "methodology_freeze_proposed.json").relative_to(ROOT)),
                                  proposed_freeze_sha256=sha(S7A / "methodology_freeze_proposed.json"),
                                  proposed_protocol_sha256=sha(S7A / "benchmark_protocol_proposed.json"),
                                  note="proposed files preserved unchanged"),
        description="locked held-out participant evaluation within HBN with disclosed historical preprocessing and "
                    "methodological pilot exposure; not external dataset validation; not a pristine methodological holdout",
        independence_audit=dict(directory=str(AUDIT.relative_to(ROOT)), manifest_sha256=AUDIT_MANIFEST_SHA,
                                participant_exposure_sha256=sha(AUDIT / "participant_exposure.tsv")),
        cohorts=dict(training_449=dict(ids_sha256=IDS["d449"], sites={"HBNsiteRU": 266, "HBNsiteCBIC": 183}),
                     primary_121=dict(ids_sha256=IDS["r121"], sites=sites, role="sole primary inferential cohort"),
                     isc_108=dict(ids_sha256=IDS["i108"], role="descriptive sensitivity (nested, overlapping)"),
                     strict_107=dict(ids_sha256=IDS["s107"], role="descriptive sensitivity (nested, overlapping); no identified "
                                     "prior methodological pilot exposure; routine preprocessing/QC applied to all"),
                     intersections=counts, membership_file_sha256=sha(DEST / "sensitivity_cohort_membership.tsv")),
        inferential_hierarchy=["1. primary_121: the three-comparison noninferiority family is the only confirmatory inference",
                               "2. isc_108 and strict_107: descriptive only, same predictions, no PASS/FAIL, cannot overturn the primary inference",
                               "3. site-specific (incl. CUNY n=4, unseen in training) and all secondary metrics: descriptive"],
        representations=dict(G0="original full production-mask PSC-SD", G0m="original on Stage 5B common support C",
                             G4="4 mm FWHM mask-normalized Gaussian on C", G8="8 mm (= B; single model)", G12="12 mm on C",
                             D8="G12 sampled at C[::4,::4,::4], origin (0,0,0), 23x28x23 (14,812), affine A·diag(4,4,4,1)",
                             A4="corrected Harvard-Oxford 63-region mean + RMS (126), atlas_rows(atlas,'F'), full shared mask, "
                                ">=10 voxels and >=50% coverage"),
        processing=dict(gaussian=f"feas.smooth: sigma = FWHM/sqrt(8 ln 2)/2 mm, truncate {feas.TRUNCATE} SD, constant boundary, "
                                 f"float64, valid where kernel mass >= {feas.MIN_MASS}",
                        support="C = shared mask AND validity at all Stage 5B scales 2,4,6,8,9,12 mm", flatten="Fortran order",
                        storage="float32 features", eligibility_threshold=ci.VOX_COVERAGE),
        classifier=dict(voxel=f"training-only >= {ci.VOX_COVERAGE} coverage support, training mean imputation/centering (float32), "
                              f"deterministic unwhitened dual-Gram PCA k={K} with sign convention, training score standardization, "
                              f"L2 logistic lbfgs max_iter 10000 tol 1e-6 C={C_VOX}",
                        A4=f"training median imputation, standardization (drop SD <= 1e-12), L2 logistic C={C_A4}, no PCA",
                        threshold="probability 0.5 (logit 0); no calibration", training="all 449 development participants; "
                        "no inner CV; no grid"),
        eligibility=["processing record COMPLETE and INCLUDE_PAIRED", "production files present; SHA-256 equal to record",
                     "geometry 91x109x91, 2 mm, frozen affine", "values finite and positive in mask, zero outside (frozen 5A policy)",
                     "identical Rest/Movie support for every representation", "non-empty common support and D8 lattice support",
                     "finite logits after frozen preprocessing", "no exclusion for difficulty; no replacement"],
        endpoint="paired ordering accuracy from continuous logits (1 / 0.5 tie / 0); chance 0.5",
        primary_family=dict(contrasts=[f"{p}-{r}" for p, r in PRIMARY], delta="processed minus reference", margin=MARGIN,
                            H0="delta <= -0.03", H1="delta > -0.03", correction="one-sided Bonferroni, alpha 0.05/3",
                            adjusted_quantile=QADJ, rule="PASS only if adjusted lower bound > -0.03 (equality does not pass)",
                            family_size_fixed=FAMILY),
        bootstrap=dict(replicates=N_BOOT, seed=BENCH_SEED, seed_derivation="Stage 5A SEED 20261208 + 7000",
                       resampling="participants within site (ci.boot_counts), paired Rest/Movie and all representations together; "
                                  "identical indices for all three primary comparisons", quantiles="numpy linear",
                       sensitivity_cohorts="ci.boot_counts on each subset's sites with the same seed (descriptive)"),
        historical_seeds=dict(stage5b_bootstrap=20266208, stage7a_independent_recheck=7202612,
                              note="max 0.0022 = 1/449 resampling difference; no changed decisions"),
        implementation_sha256=impl)
    jdump("approved_methodology_freeze.json", freeze)
    wtext("approved_benchmark_protocol.md", protocol_md(freeze))
    fs = sha(DEST / "approved_methodology_freeze.json")
    state.update(freeze_sha256=fs, membership_sha256=sha(DEST / "sensitivity_cohort_membership.tsv"))
    phase_checksum("A_freeze", [DEST / f for f in ("approved_methodology_freeze.json", "approved_benchmark_protocol.md",
                                                   "sensitivity_cohort_membership.tsv", "training_roster.tsv", "benchmark_roster.tsv",
                                                   "benchmark_independence_audit.tsv", "benchmark_independence_audit.md",
                                                   "benchmark_precision_limitations.md", "authoritative_source_registry.tsv")])
    log(f"FREEZE written {freeze['frozen_at']} sha256 {fs}")
    return freeze


def precision_md():
    from scipy.stats import norm
    z = norm.ppf(1 - QADJ)
    L = ["# Benchmark precision limitations (written in Phase A, before any reserve image access)", "",
         "All numbers below are arithmetic or hypothetical scenarios. None uses reserve predictions.", "",
         "| Cohort | n | One participant (accuracy units) | 0.03 margin in participants |", "|---|---:|---:|---:|"]
    for nm, n in (("primary 121", 121), ("ISC 108 (descriptive)", 108), ("pilot-unexposed 107 (descriptive)", 107)):
        L.append(f"| {nm} | {n} | {1 / n:.5f} | {0.03 * n:.2f} |")
    L += ["", f"Hypothetical expected Bonferroni-3 one-sided lower bound (normal approximation, z = {z:.3f}). The per-participant "
          "correctness difference is assumed to be -1, 0 or +1, and ties are ignored. Here d is the fraction of discordant participants "
          "and δ the true difference.", "",
          "| n | d | δ = -0.02 | δ = 0 | δ = +0.02 | δ = +0.04 |", "|---:|---:|---:|---:|---:|---:|"]
    for n in (121, 107):
        for d in (0.02, 0.05, 0.10, 0.15, 0.20):
            cells = []
            for dl in (-0.02, 0.0, 0.02, 0.04):
                v = d - dl ** 2
                cells.append("—" if v <= 0 or abs(dl) > d else f"{dl - z * np.sqrt(v / n):+.4f}")
            L.append(f"| {n} | {d:.2f} | " + " | ".join(cells) + " |")
    L += ["", "**Implications**",
          "- With few discordant participants the bootstrap distribution is discrete and can be degenerate. Zero discordance gives a lower bound equal to 0, which passes the test but carries little information. Any degeneracy is reported.",
          "- A high point estimate can still fail to establish noninferiority when discordance is moderate (d ≥ 0.10). This is accepted without changing the margin.",
          "- Failing to establish noninferiority is different from evidence of inferiority. Inferiority is reported only if the companion adjusted upper bound falls below -0.03.",
          "- Uncertainty is conditional on the fitted development-trained models. The participant bootstrap does not resample training.",
          "- CUNY (n = 4) is absent from training. Its site-level estimates are anecdotal."]
    return "\n".join(L) + "\n"


def protocol_md(fr):
    L = ["# Approved locked benchmark protocol (Stage 7, locked_benchmark_v01)", "",
         f"Status: {fr['status']}. Frozen at {fr['frozen_at']} (job {fr['job']}{', SMOKE' if SMOKE else ''}), before any reserve image access.", "",
         "Scope: a locked held-out participant evaluation within HBN, with disclosed historical preprocessing and methodological pilot exposure "
         f"(independence audit 10184263, manifest {AUDIT_MANIFEST_SHA[:16]}…). This is not external dataset validation.", "",
         "## Cohorts and hierarchy",
         f"- Training: the fixed 449 development participants (ids sha {IDS['d449'][:16]}…).",
         f"- **Primary (sole inferential cohort): the original 121 reserve** (sha {IDS['r121'][:16]}…). Sites: RU 67, CBIC 50, CUNY 4. CUNY is absent from training.",
         f"- Descriptive: the ISC-admitted 108 (sha {IDS['i108'][:16]}…).",
         f"- Descriptive: 107 participants with no identified prior methodological pilot exposure (sha {IDS['s107'][:16]}…).",
         "- The 107 and 108 overlap (99 shared) and are nested in the 121. They are not independent replications, carry no PASS/FAIL decisions and cannot overturn the primary inference.", "",
         "## Representations and models",
         "- Exactly seven representations: G0, G0m, G4, G8 (= B), G12, D8 and corrected A4.",
         f"- Voxel models: PCA k = {K} and logistic C = {C_VOX}. A4: logistic C = {C_A4}, no PCA.",
         "- No inner cross-validation, no hyperparameter grid, no new representations and no clinical prediction.", "",
         "## Endpoint and inference",
         "- Endpoint: paired ordering accuracy, computed from continuous logits.",
         "- Primary family: D8 − G0m, G12 − G0m and D8 − G12. Margin 0.03; one-sided Bonferroni α = 0.05/3. PASS only if the adjusted lower bound is strictly greater than −0.03.",
         f"- Bootstrap: {N_BOOT} site-stratified participant replicates, seed {BENCH_SEED}, identical indices across the three comparisons, linear quantiles.",
         "- The family size stays at 3 regardless of outcomes.", "",
         "## Sequence",
         "- A: freeze. B: development-only fitting and verification. C: reserve predictions written and checksummed before scoring. D: locked statistics.",
         "- No change to models or methods after results are seen. If a defect is found: document it, preserve outputs and stop."]
    return "\n".join(L) + "\n"


INDEP_MD = """# Benchmark independence audit (accepted)

The authoritative audit is `{audit}` (manifest sha256 `{msha}`; original report sha256 `{osha}`). It is preserved unchanged. This
document restates the accepted findings using the terminology amended at Stage 7 approval.

**Classification of the benchmark.** A locked held-out participant evaluation within HBN, with disclosed historical preprocessing and
methodological pilot exposure. It is not external dataset validation and not a completely pristine methodological holdout.

| Category | Reserve involvement |
|---|---|
| Routine production preprocessing and QC | all 121: Stage 2 PSC-SD production, multiscale cache, admission audits; ISC maps for 108 computed against development-only references and never used by any model |
| Historical technical preprocessing-rule development | 3 participants (single-subject and 24-subject validations informing fixed FD-censoring, intensity and zero-occupancy rules), plus descriptive boundary diagnostics on 5 of the 11 below |
| Historical non-predictive representation selection | 11 participants in the Stage 3 representation-quality pilot. Rejecting alternative PSC-SD variants (B, C) and retaining the original maps **was a methodological selection decision**. It used split-half, difference-map fidelity and identification metrics, not condition-classification performance. |
| Current predictive model training | none (449 only) |
| Current representation-scale selection (G12 / D8; k, C) | none; selected on the 449 only. No evidence that reserve results determined the current Stage 5B scales or classifier settings |
| Predictive evaluation | none before this benchmark |

The 107-person subset is described as having **no identified prior methodological pilot exposure**, not as untouched data. Every
participant underwent routine preprocessing and QC. Of the 14 pilot-exposed participants, 9 are in the ISC-108. The two listing-only
participants (never processed) remain in the 107.

**Incident (documented).** During the audit, a one-row preview displayed one `internalizing` value of one **development** participant
from an EEG-project metadata file. No reserve outcome was displayed or used. No phenotype outcome value is accessed by this benchmark.
"""


# ============================================================================ Phase B
def phase_b(state, workers, tmp):
    g = "B"
    log("PHASE B — development-only representations and final fitting (no reserve images)")
    roster, folds, plan, n121, n108 = ci.load_cohort()
    n = len(roster)
    pids = roster.participant_id.tolist()
    require(n == 449 and roster_sha(pids) == IDS["d449"], "449 roster")
    rec = ci.read_records(roster)
    affine = np.array(plan["affine"])
    atlas, labels, aff_a, aplan = ai.load_atlas(verify=True)
    aF = ai.atlas_rows(atlas, "F")
    okF = all(np.array_equal(np.sort(ai.convert_flat(np.flatnonzero(aF[r]), "F", "C")), np.flatnonzero(atlas[r])) for r in range(63))
    check("corrected atlas: frozen checksum; F-order rows select the physical (C-order) region voxels via 3D coordinates", okF, "", g)
    ric = [np.flatnonzero(aF[r]) for r in range(63)]
    sizes = atlas.sum(1).astype(float)
    with mp.get_context("spawn").Pool(workers) as pool:
        mres = pool.map(msi.w_mask, [(p, rec[p]["output_sha256"]) for p in pids], chunksize=8)
    require(all(r[1] for r in mres), "mask SHA-256")
    U = np.unique(np.concatenate([r[2] for r in mres]))
    acc = set()
    for r in mres:
        m = np.zeros(int(np.prod(SHAPE)), bool); m[r[2]] = True
        acc.update(np.flatnonzero(flatF(m.reshape(SHAPE, order="F")[::4, ::4, ::4])).tolist())
    Us8 = np.array(sorted(acc), dtype=np.int64)
    del mres
    s5 = json.loads((S5B / "checkpoint/image_summaries.json").read_text())
    check("training union columns reproduce Stage 5B (native 350,893; D8 lattice 5,493)",
          U.size == s5["union_native"] and Us8.size == s5["union_target"]["D8"], f"{U.size}, {Us8.size}", g)
    shapes = {r: (2 * n, U.size) for r in NATIVE}
    shapes["D8"] = (2 * n, Us8.size)
    paths = {}
    for r, shp in shapes.items():
        paths[r] = str(tmp / f"X_{r}.f32")
        mm = np.memmap(paths[r], dtype=np.float32, mode="w+", shape=shp)
        for a0 in range(0, shp[0], 64):
            mm[a0:a0 + 64] = np.nan
        mm.flush(); del mm
    outs = [None] * n
    with mp.get_context("spawn").Pool(workers, initializer=w_init_train, initargs=(paths, shapes, U, Us8, ric, sizes, affine)) as pool:
        for k, o in enumerate(pool.imap_unordered(w_train, [(i, p, rec[p]["output_sha256"]) for i, p in enumerate(pids)], chunksize=2)):
            require("error" not in o, "training image processing failed: " + o.get("error", ""))
            outs[o["i"]] = o
            if (k + 1) % 100 == 0:
                log(f"training images {k + 1}/{n}")
    F = pd.DataFrame([dict(pid=o["pid"], **{k: v for k, v in o["flags"].items() if k != "n_valid"}) for o in outs])
    ref_n = {p["pid"]: (p["n_common"], p["n_sampled"]["D8"]) for p in s5["participants"]}
    check("training inputs: SHA-256 = records, geometry, finite-positive in mask, zero outside, paired support",
          bool(F[["sha_ok", "geometry_ok", "finite_positive_ok", "zero_outside_ok", "paired_support_ok"]].all().all()), "", g)
    check("training common support = intersection of all six scales; per-participant |C| and |D8| equal Stage 5B",
          bool(F.common_support_is_intersection_all_scales.all()) and all(ref_n[r.pid] == (r.n_C, r.n_D8) for r in F.itertuples()), "", g)
    check("training D8 geometry 23x28x23 and exact equality with G12 at sampled coordinates",
          bool(F.d8_shape_ok.all() and F.d8_equals_g12_sampled.all()), "", g)
    T = np.empty((2 * n, 126))
    for i, o in enumerate(outs):
        T[2 * i], T[2 * i + 1] = o["a4"]
    check("A4 regional features: 126 columns (63 means, 63 RMS), original order", T.shape[1] == 126, "", g)
    ctxs, _ = ci.build_contexts(roster, folds)
    c1 = [c for c in ctxs if c["scheme"] == "nested" and c["outer"] == 1 and c["inner"] == 0][0]
    rows = lambda p: np.column_stack([2 * p, 2 * p + 1]).ravel()
    rtr, rte, rall = rows(c1["tr"]), rows(c1["te"]), np.arange(2 * n)
    ver, fold1, final, finfo = [], {}, {}, {}
    for r in VOX:
        t = time.time()
        X = np.array(np.memmap(paths[r], dtype=np.float32, mode="r", shape=shapes[r]))
        P1, i1 = fit_voxel(X, rtr)
        z_mine = apply_voxel(P1, X[np.ix_(rte, P1["S"])])
        VP = ~np.isnan(X[0::2])
        Str, Ste, _ = ci.voxel_pca(X, VP, c1, rtr, rte, None, None, min(max(ci.KS), 2 * len(c1["tr"]) - 2))
        Ztr, Zte = ci.std_scores(Str, Ste)
        m0, _ = ci.fit_lr(Ztr[:, :K], np.tile([0, 1], len(c1["tr"])), C_VOX)
        z_orig = m0.decision_function(Zte[:, :K])
        z_saved = msi.load_pred(S5B / f"checkpoint/pred_{r}__img.npz")["fixed"][rte]
        d_orig, d_saved = float(np.abs(z_mine - z_orig).max()), float(np.abs(z_mine - z_saved).max())
        same_pairs = bool(np.array_equal(corr_of(z_mine), corr_of(z_saved)))
        ver.append(dict(representation=r, check="outer-fold-1 logits: frozen-fit implementation vs Stage 5A voxel_pca/std_scores/fit_lr",
                        value=d_orig, tolerance=FIT_TOL, status="PASS" if d_orig <= FIT_TOL else "FAIL"))
        ver.append(dict(representation=r, check="outer-fold-1 logits vs saved Stage 5B fixed-capacity (k64, C10) predictions (9852405)",
                        value=d_saved, tolerance=APPLY_TOL, status="PASS" if d_saved <= APPLY_TOL and same_pairs else "FAIL",
                        detail=f"paired correctness identical: {same_pairs}"))
        fold1[r] = P1
        Pf, inf = fit_voxel(X, rall)
        final[r], finfo[r] = Pf, inf
        ver.append(dict(representation=r, check="final fit (449): support voxels / components / converged / sklearn-vs-manual logit",
                        value=inf["sk_vs_manual"], tolerance=1e-9, status="PASS" if inf["converged"] and inf["components"] == K
                        and inf["sk_vs_manual"] < 1e-9 else "FAIL",
                        detail=f"support {inf['support_voxels']}; k {inf['components']}; train missing {inf['train_missing_fraction']:.4f}; "
                               f"EV sum {inf['explained_variance_sum']:.4f}"))
        del X, VP, Str, Ste
        log(f"{r}: fold1 vs original {d_orig:.2e}, vs saved {d_saved:.2e}; final support {inf['support_voxels']} ({time.time() - t:.0f}s)")
    PA1, _ = fit_a4(T[rtr])
    zA = apply_a4(PA1, T[rte])
    zA_saved = np.load(COR / "checkpoint/pred_corrected_A4.npz")["logit"][rte]
    sel = pd.read_csv(COR / "corrected_selected_hyperparameters.tsv", sep="\t")
    c_f1 = float(sel[(sel.config == "A4") & (sel.scheme == "nested") & (sel.outer_fold == 1)].C.iloc[0])
    dA = float(np.abs(zA - zA_saved).max())
    ver.append(dict(representation="A4", check="outer-fold-1 logits vs corrected A4 (9894342; fold-1 selected C=1)", value=dA,
                    tolerance=A4_TOL, status="PASS" if dA <= A4_TOL and c_f1 == 1.0 else "FAIL", detail=f"fold-1 C {c_f1}"))
    fold1["A4"] = PA1
    PAf, iA = fit_a4(T)
    final["A4"], finfo["A4"] = PAf, iA
    ver.append(dict(representation="A4", check="final fit (449): features kept / converged", value=iA["features_kept"], tolerance="",
                    status="PASS" if iA["converged"] else "FAIL", detail=f"{iA['features_kept']} of {iA['features_input']} features"))
    for P in (final, fold1):
        for r in VOX:
            require(P[r]["V"].shape[1] == K, "64 components")
    # apply-path verification on outer-fold-1 held-out DEVELOPMENT participants (benchmark extraction code path)
    te_ids = [pids[i] for i in c1["te"]]
    sup1 = {r: (U[fold1[r]["S"]] if r in NATIVE else Us8[fold1[r]["S"]]) for r in VOX}
    ext = extract(te_ids, sup1, ric, sizes, affine, workers)
    zp = predict(ext, fold1)
    ok_ap = []
    Xd = {}
    for r in VOX:
        X = np.memmap(paths[r], dtype=np.float32, mode="r", shape=shapes[r])
        zr = apply_voxel(fold1[r], np.asarray(X[rte][:, fold1[r]["S"]]))
        Xd[r] = zr
        d = float(np.abs(zp[r] - zr).max())
        ok_ap.append(d <= APPLY_TOL and np.array_equal(corr_of(zp[r]), corr_of(zr)))
        ver.append(dict(representation=r, check="benchmark extraction path (files -> derive -> support vector -> frozen model) = memmap path",
                        value=d, tolerance=APPLY_TOL, status="PASS" if ok_ap[-1] else "FAIL", detail=f"{len(te_ids)} development participants"))
    dA2 = float(np.abs(zp["A4"] - apply_a4(PA1, T[rte])).max())
    ver.append(dict(representation="A4", check="benchmark extraction path = training-pass features", value=dA2, tolerance=1e-12,
                    status="PASS" if dA2 <= 1e-12 else "FAIL"))
    vdf = pd.DataFrame(ver)
    check("Phase B implementation verification (fold-1 exact reproduction, saved-logit agreement, extraction path, final fits)",
          bool((vdf.status == "PASS").all()), vdf[vdf.status != "PASS"].check.tolist()[:3], g)
    # persist
    save_models(DEST / "final_models.npz", final)
    tr_sha = sha(DEST / "training_roster.tsv")
    reg = dict(job=JOB, smoke=SMOKE, created=datetime.datetime.now().isoformat(timespec="seconds"), n_models=len(final),
               models=sorted(final), aliases={"B": "G8"}, training=dict(n_participants=n, n_rows=2 * n, roster_ids_sha256=IDS["d449"],
               training_roster_file_sha256=tr_sha, inputs_sha256=hashlib.sha256("".join(
                   rec[p]["output_sha256"][f] for p in pids for f in sorted(rec[p]["output_sha256"])).encode()).hexdigest(),
               label_encoding="Rest 0 / Movie 1; rows 2i Rest, 2i+1 Movie"),
               hyperparameters=dict(voxel=dict(pca_components=K, C=C_VOX, coverage=ci.VOX_COVERAGE), A4=dict(C=C_A4, pca=None),
                                    solver="lbfgs", max_iter=10000, tol=1e-6, penalty="l2"),
               column_spaces=dict(native="global Fortran-flat index on 91x109x91", D8="Fortran-flat index on 23x28x23 lattice"),
               per_model={}, artifact="final_models.npz", artifact_sha256=sha(DEST / "final_models.npz"))
    for r in REPS:
        P = final[r]
        info = {k: v for k, v in finfo[r].items() if k != "train_logit"}
        info["training_paired_accuracy_in_sample"] = float(corr_of(finfo[r]["train_logit"]).mean())
        info["array_sha256"] = {k: arr_sha(v) for k, v in P.items()}
        info["shapes"] = {k: list(np.shape(v)) for k, v in P.items()}
        if r in VOX:
            info["support_global_indices_sha256"] = arr_sha(U[P["S"]] if r in NATIVE else Us8[P["S"]])
        reg["per_model"][r] = info
    jdump("final_model_registry.json", reg)
    tsv(vdf, "final_training_verification.tsv")
    np.savez(DEST / "model_supports.npz", **{r: (U[final[r]["S"]] if r in NATIVE else Us8[final[r]["S"]]) for r in VOX})
    check("exactly seven final models (B aliases G8; no separate model)", sorted(final) == sorted(REPS) and len(final) == 7, sorted(final), g)
    state.update(models_sha256=sha(DEST / "final_models.npz"), registry_sha256=sha(DEST / "final_model_registry.json"))
    phase_checksum("B_models", [DEST / f for f in ("final_models.npz", "final_model_registry.json", "final_training_verification.tsv",
                                                   "model_supports.npz")])
    for pth in paths.values():
        Path(pth).unlink(missing_ok=True)
    smoke_ctx = dict(te_ids=te_ids, fold1=fold1, sup1=sup1, ext=ext, zp=zp) if SMOKE else None
    return dict(ric=ric, sizes=sizes, affine=affine, roster=roster, smoke=smoke_ctx,
                ok=bool((vdf.status == "PASS").all()))


def extract(ids, supports, ric, sizes, affine, workers):
    with mp.get_context("spawn").Pool(workers, initializer=w_init_extract, initargs=(supports, ric, sizes, affine)) as pool:
        ext = pool.map(w_extract, ids, chunksize=2)
    errs = [e for e in ext if "error" in e]
    require(not errs, "extraction error: " + (errs[0]["error"] if errs else ""))
    return ext


def predict(ext, models):
    z = {}
    for r in VOX:
        z[r] = np.full(2 * len(ext), np.nan)
        for i, e in enumerate(ext):
            if "vec" in e:
                z[r][2 * i:2 * i + 2] = apply_voxel(models[r], e["vec"][r])
    z["A4"] = np.full(2 * len(ext), np.nan)
    for i, e in enumerate(ext):
        if "a4" in e:
            z["A4"][2 * i:2 * i + 2] = apply_a4(models["A4"], e["a4"])
    return z


# ============================================================================ Phase C
def phase_c(state, bctx, workers):
    g = "C"
    if SMOKE:
        sm = bctx["smoke"]
        log("PHASE C (SMOKE) — pseudo-benchmark: outer-fold-1 DEVELOPMENT participants with fold-1 models; reserve gate closed")
        refused = False
        try:
            gate_reserve(state, smoke=True)
        except RuntimeError:
            refused = True
        check("SMOKE: reserve gate refused access", refused, "", g)
        ids, ext, z = sm["te_ids"], sm["ext"], sm["zp"]
        sites = bctx["roster"].set_index("participant_id").site.reindex(ids).to_numpy()
        mem = pd.DataFrame(dict(participant_id=ids, site=sites, primary_121=True))
        k = np.arange(len(ids))
        mem["isc_108"], mem["strict_107"] = k % 10 != 0, k % 7 != 0      # synthetic stand-in subsets (smoke only)
        mem["pilot_exposed"], mem["listing_only"] = ~mem.strict_107, False
        tsv(mem, "smoke_pseudo_cohort_membership.tsv")
        sup = sm["sup1"]
    else:
        log("PHASE C — locked benchmark prediction (reserve gate)")
        ids = gate_reserve(state, smoke=False)
        mem = pd.read_csv(DEST / "sensitivity_cohort_membership.tsv", sep="\t")
        models = load_models(DEST / "final_models.npz")
        sup = dict(np.load(DEST / "model_supports.npz"))
        log(f"reserve gate open: {len(ids)} participants; freeze {state['freeze_sha256'][:16]}; models {state['models_sha256'][:16]}")
        ext = extract(ids, sup, bctx["ric"], bctx["sizes"], bctx["affine"], workers)
        z = predict(ext, models)
    mem = mem.set_index("participant_id").loc[ids].reset_index()
    el = []
    for i, e in enumerate(ext):
        f = e["flags"]
        row = dict(participant_id=e["pid"], site=mem.site.iloc[i], isc_108=bool(mem.isc_108.iloc[i]), strict_107=bool(mem.strict_107.iloc[i]))
        keys = ["record_ok", "files_ok", "sha_ok", "geometry_ok", "finite_positive_ok", "zero_outside_ok", "paired_support_ok",
                "support_nonempty_ok"]
        for kk in keys:
            row[kk] = bool(f.get(kk, False))
        row["features_finite_ok"] = bool(all(np.isfinite(z[r][2 * i:2 * i + 2]).all() for r in REPS))
        row["representations_finite"] = ";".join(r for r in REPS if np.isfinite(z[r][2 * i:2 * i + 2]).all())
        reason = next((kk for kk in keys + ["features_finite_ok"] if not row[kk]), "")
        row["eligible"] = reason == ""
        row["exclusion_reason"] = reason
        row.update(common_support_intersection=f.get("common_support_is_intersection_all_scales"), d8_shape_ok=f.get("d8_shape_ok"),
                   d8_equals_g12_sampled=f.get("d8_equals_g12_sampled"), a4_sha_ok=f.get("a4_sha_ok"))
        el.append(row)
    el = pd.DataFrame(el)
    tsv(el, "benchmark_eligibility.tsv")
    inv = []
    for i, e in enumerate(ext):
        f = e["flags"]
        for r in REPS:
            if r == "A4":
                vs = f.get("a4_regions_eligible", np.nan)
            else:
                vs = f.get("n_mask") if r == "G0" else (f.get("n_D8") if r == "D8" else f.get("n_C"))
            inv.append(dict(participant_id=e["pid"], representation=LABEL.get(r, r), grid="23x28x23" if r == "D8" else
                            ("63 regions" if r == "A4" else "91x109x91"), valid_spatial_samples=vs,
                            model_support_size=(len(sup[r]) if r in VOX else 126),
                            model_support_present_fraction=(e.get("support_present", {}).get(r, np.nan) if r in VOX else np.nan),
                            raw_float32_bytes_valid=(vs * 4 if r != "A4" and vs == vs and vs is not None else np.nan)))
    tsv(pd.DataFrame(inv), "representation_inventory.tsv")
    rows = []
    for i, pid in enumerate(ids):
        for r in REPS:
            for c, lab in ((0, "rest"), (1, "movie")):
                lg = z[r][2 * i + c]
                rows.append(dict(participant_id=pid, site=mem.site.iloc[i], isc_108=bool(mem.isc_108.iloc[i]),
                                 strict_107=bool(mem.strict_107.iloc[i]), eligible=bool(el.eligible.iloc[i]),
                                 representation=r, condition=lab, label=c, logit=lg,
                                 probability=1 / (1 + np.exp(-lg)) if np.isfinite(lg) else np.nan,
                                 predicted_class=int(lg >= 0) if np.isfinite(lg) else -1))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(DEST / "benchmark_predictions.tsv.gz", sep="\t", index=False, float_format="%.17g")
    state["predictions_sha256"] = sha(DEST / "benchmark_predictions.tsv.gz")
    phase_checksum("C_predictions_before_scoring", [DEST / f for f in ("benchmark_predictions.tsv.gz", "benchmark_eligibility.tsv",
                                                                       "representation_inventory.tsv")])
    check("predictions written and checksummed before any scoring", (DEST / "benchmark_predictions.tsv.gz").exists(),
          state["predictions_sha256"][:16], g)
    log(f"predictions written: {len(ids)} participants; eligible {int(el.eligible.sum())}; sha {state['predictions_sha256'][:16]}")


# ============================================================================ Phase D
def zmat(pdf, ids, r):
    d = pdf[(pdf.representation == r) & pdf.participant_id.isin(ids)].pivot(index="participant_id", columns="condition",
                                                                             values="logit").loc[ids]
    z = np.empty(2 * len(ids)); z[0::2] = d["rest"].to_numpy(); z[1::2] = d["movie"].to_numpy()
    return z


def phase_d(state):
    g = "D"
    log("PHASE D — locked statistical evaluation (from the written prediction file)")
    require(sha(DEST / "benchmark_predictions.tsv.gz") == state["predictions_sha256"], "prediction file unchanged since Phase C")
    pdf = pd.read_csv(DEST / "benchmark_predictions.tsv.gz", sep="\t")
    el = pd.read_csv(DEST / "benchmark_eligibility.tsv", sep="\t")
    ids_all = sorted(el.participant_id)
    elig = el[el.eligible].sort_values("participant_id")
    fin = {r: set(pdf[(pdf.representation == r)].groupby("participant_id").logit.apply(lambda s: np.isfinite(s).all()).pipe(
        lambda s: s[s].index)) for r in REPS}
    common = [p for p in elig.participant_id if all(p in fin[r] for r in ("G0m", "G12", "D8"))]
    allrep = [p for p in elig.participant_id if all(p in fin[r] for r in REPS)]
    check("common primary cohort defined over eligible participants with finite G0m, G12, D8", len(common) > 0, len(common), g)
    site_of = el.set_index("participant_id").site
    cohort_ids = {"primary_121": common,
                  "isc_108": [p for p in common if el.set_index("participant_id").isc_108[p]],
                  "strict_107": [p for p in common if el.set_index("participant_id").strict_107[p]]}
    out = {}
    for cname, ids in cohort_ids.items():
        sites = site_of.loc[ids].to_numpy()
        Cm = ci.boot_counts(sites, N_BOOT, BENCH_SEED)
        Z = {r: zmat(pdf, ids, r) for r in REPS if all(p in fin[r] for p in ids)}
        perf, BS = {}, {}
        for r in Z:
            perf[r], BS[r] = rep_metrics(Z[r], Cm)
        pc = [contrast(p, rf, Z, BS, sites, inferential=(cname == "primary_121")) for p, rf in PRIMARY]
        dc = [contrast(p, rf, Z, BS, sites, inferential=False) for p, rf in DESCRIPTIVE if p in Z and rf in Z]
        out[cname] = dict(ids=ids, sites=sites, Z=Z, perf=perf, BS=BS, primary=pc, descriptive=dc, Cm_sha=arr_sha(Cm))
    P = out["primary_121"]
    # ---- tables
    perf = pd.DataFrame([dict(cohort="primary_121", representation=LABEL.get(r, r), **v) for r, v in P["perf"].items()])
    perf["eligible_participants_with_finite_logits"] = [len([p for p in elig.participant_id if p in fin[r]]) for r in P["perf"]]
    perf["note"] = "fixed threshold logit 0 (p = 0.5); no calibration; CIs: 20,000 site-stratified participant bootstrap; descriptive"
    tsv(perf, "benchmark_performance_summary.tsv")
    ni = pd.DataFrame(P["primary"])
    ni["family"] = "primary noninferiority (Bonferroni 3), cohort primary_121"
    ni["adjusted_alpha"] = QADJ
    ni["n_boot"], ni["seed"] = N_BOOT, BENCH_SEED
    ni["uncertainty_note"] = "conditional on the fitted development-trained models"
    tsv(ni, "primary_noninferiority.tsv")
    disc = []
    for cname in COHORTS:
        for row in out[cname]["primary"] + out[cname]["descriptive"]:
            disc.append(dict(cohort=cname, contrast=row["contrast"], n=row["n_common"], **{k: row[k] for k in (
                "both_correct", "both_incorrect", "processed_better", "reference_better", "discordant_participants",
                "ties_processed", "ties_reference")}))
    tsv(pd.DataFrame(disc), "paired_discordance_summary.tsv")
    sec = pd.DataFrame(P["descriptive"])
    sec["label"] = "descriptive secondary comparison (no formal anatomical-superiority claim; no new preferred representation)"
    tsv(sec, "secondary_comparisons.tsv")
    for cname, fname in (("isc_108", "nested108_sensitivity.tsv"), ("strict_107", "nested107_sensitivity.tsv")):
        o = out[cname]
        rows = [dict(cohort=cname, kind="representation", item=LABEL.get(r, r), n=v["n_participants"],
                     paired_ordering_accuracy=v["paired_ordering_accuracy"], ci95_low=v["paired_accuracy_ci95_low"],
                     ci95_high=v["paired_accuracy_ci95_high"], ranking_loss=v["ranking_loss"], auroc=v["auroc"],
                     balanced_accuracy=v["balanced_accuracy"]) for r, v in o["perf"].items()]
        rows += [dict(cohort=cname, kind="primary contrast (descriptive)", item=c["contrast"], n=c["n_common"],
                      difference=c["difference"], ci95_low=c["ci95_two_sided_low"], ci95_high=c["ci95_two_sided_high"],
                      bonferroni3_lower_descriptive=c["bonferroni3_one_sided_lower"], discordant=c["discordant_participants"],
                      processed_better=c["processed_better"], reference_better=c["reference_better"]) for c in o["primary"]]
        df = pd.DataFrame(rows)
        df["label"] = ("descriptive nested sensitivity; overlapping subset of the 121; same final-model predictions; no PASS/FAIL; "
                       "cannot overturn the primary inference; not an independent replication")
        tsv(df, fname)
    comp = []
    for cname in COHORTS:
        o = out[cname]
        for r, v in o["perf"].items():
            comp.append(dict(cohort=cname, cohort_label=COHORT_LABEL[cname], quantity=f"paired accuracy {LABEL.get(r, r)}", n=v["n_participants"],
                             estimate=v["paired_ordering_accuracy"], ci95_low=v["paired_accuracy_ci95_low"], ci95_high=v["paired_accuracy_ci95_high"]))
        for c in o["primary"]:
            comp.append(dict(cohort=cname, cohort_label=COHORT_LABEL[cname], quantity=f"difference {c['contrast']}", n=c["n_common"],
                             estimate=c["difference"], ci95_low=c["ci95_two_sided_low"], ci95_high=c["ci95_two_sided_high"],
                             bonferroni3_lower=c["bonferroni3_one_sided_lower"], decision=c["decision"]))
    comp = pd.DataFrame(comp)
    base = comp[comp.cohort == "primary_121"].set_index("quantity").estimate
    comp["minus_primary_121"] = comp.estimate - comp.quantity.map(base)
    tsv(comp, "sensitivity_cohort_comparison.tsv")
    mem_out = el[["participant_id", "site", "isc_108", "strict_107", "eligible"]].copy()
    mem_out["in_common_primary_cohort"] = mem_out.participant_id.isin(common)
    if not SMOKE:
        m0 = pd.read_csv(DEST / "sensitivity_cohort_membership.tsv", sep="\t")
        mem_out = m0.merge(mem_out[["participant_id", "eligible", "in_common_primary_cohort"]], on="participant_id")
        tsv(mem_out, "sensitivity_cohort_membership_analysis.tsv")
    # site-specific + thresholds
    srow, trow = [], []
    for s in sorted(set(P["sites"])):
        ms = P["sites"] == s
        for r, z in P["Z"].items():
            zz = z.reshape(-1, 2)[ms].ravel()
            y = np.tile([0, 1], ms.sum())
            pm, im = ci.paired_metrics(zz), ci.image_metrics(y, zz)
            srow.append(dict(site=s, n=int(ms.sum()), representation=LABEL.get(r, r), paired_ordering_accuracy=pm["paired_ordering_accuracy"],
                             ranking_loss=pm["ranking_loss"], auroc=im["auroc"], balanced_accuracy=im["balanced_accuracy"],
                             sensitivity=im["sensitivity"], specificity=im["specificity"], proportion_predicted_movie=float((zz >= 0).mean()),
                             note=("CUNY: absent from the 449 training cohort; n = %d; anecdotal, no generalizability claim" % ms.sum())
                             if s == "HBNsiteCUNY" else "descriptive; final models trained on combined RU+CBIC; not cross-site transfer"))
        for c in P["primary"]:
            d = json.loads(c["site_differences"])[s]
            srow.append(dict(site=s, n=d["n"], representation=f"difference {c['contrast']}", paired_ordering_accuracy=d["difference"],
                             note="primary-contrast point difference (descriptive)"))
    for cname in COHORTS:
        o = out[cname]
        for grp in ["all"] + sorted(set(o["sites"])):
            ms = np.ones(len(o["ids"]), bool) if grp == "all" else o["sites"] == grp
            for r, z in o["Z"].items():
                zz = z.reshape(-1, 2)[ms]
                trow.append(dict(cohort=cname, site=grp, n=int(ms.sum()), representation=LABEL.get(r, r),
                                 rest_predicted_movie=float((zz[:, 0] >= 0).mean()), movie_predicted_movie=float((zz[:, 1] >= 0).mean()),
                                 overall_predicted_movie=float((zz >= 0).mean()), both_images_same_class=float(((zz[:, 0] >= 0) == (zz[:, 1] >= 0)).mean()),
                                 median_rest_logit=float(np.median(zz[:, 0])), median_movie_logit=float(np.median(zz[:, 1])),
                                 mean_rest_logit=float(zz[:, 0].mean()), mean_movie_logit=float(zz[:, 1].mean()),
                                 threshold="logit 0 (p 0.5), original; not adjusted"))
    tsv(pd.DataFrame(srow), "site_specific_metrics.tsv")
    tsv(pd.DataFrame(trow), "threshold_diagnostics.tsv")
    # compactness
    inv = pd.read_csv(DEST / "representation_inventory.tsv", sep="\t")
    inv = inv[inv.participant_id.isin(common)]
    reg = json.loads((DEST / "final_model_registry.json").read_text())
    cmp_ = []
    g0med = inv[inv.representation == "G0"].valid_spatial_samples.median()
    for r in REPS:
        lab = LABEL.get(r, r)
        v = inv[inv.representation == lab].valid_spatial_samples
        full = 14812 if r == "D8" else (np.nan if r == "A4" else 902629)
        cmp_.append(dict(representation=lab, grid="23x28x23" if r == "D8" else ("63 atlas regions" if r == "A4" else "91x109x91"),
                         full_grid_samples=full, full_grid_reduction_vs_native=902629 / full if full == full else np.nan,
                         benchmark_valid_samples_median=v.median(), benchmark_valid_samples_min=v.min(), benchmark_valid_samples_max=v.max(),
                         valid_support_reduction_vs_G0_median=g0med / v.median() if r != "A4" else np.nan,
                         model_input_features=(reg["per_model"][r]["support_voxels"] if r in VOX else reg["per_model"]["A4"]["features_kept"]),
                         classifier_dimensionality=(K if r in VOX else reg["per_model"]["A4"]["features_kept"]),
                         raw_float32_bytes_per_image_median=v.median() * 4 if r != "A4" else 126 * 8,
                         benchmark_paired_accuracy=P["perf"][r]["paired_ordering_accuracy"] if r in P["perf"] else np.nan,
                         note="spatial sampling / raw-array reduction is not classifier-dimensionality reduction (all voxel models use 64 PCA scores)"))
    cmp_ = pd.DataFrame(cmp_)
    tsv(cmp_, "spatial_compactness_summary.tsv")
    # development vs benchmark
    perf5 = pd.read_csv(S5B / "performance_summary.tsv", sep="\t").set_index("config")
    fc = pd.read_csv(S5B / "fixed_capacity_sensitivity.tsv", sep="\t").set_index("representation")
    m389 = pd.read_csv(S2B / "matched_cohort_condition_performance.tsv", sep="\t")
    m389 = m389[m389.cohort == "target_389"].set_index("representation")
    cor = pd.read_csv(COR / "corrected_performance_summary.tsv", sep="\t").set_index("config")
    ni5 = pd.read_csv(S5B / "primary_noninferiority.tsv", sep="\t").set_index("processed")
    fs5 = pd.read_csv(S5B / "filtering_vs_sampling_contrasts.tsv", sep="\t").set_index("downsampled")
    dvb = []
    for r in REPS:
        lab = LABEL.get(r, r)
        if r == "A4":
            dv, dl, dh = cor.loc["A4", ["paired_ordering_accuracy", "paired_ordering_accuracy_ci_low", "paired_ordering_accuracy_ci_high"]]
            fx, m3, m3l, m3h = np.nan, np.nan, np.nan, np.nan
        else:
            dv, dl, dh = perf5.loc[f"{r}__img", ["paired_ordering_accuracy", "paired_ordering_accuracy_ci_low", "paired_ordering_accuracy_ci_high"]]
            fx = fc.loc[r, "fixed_k64_C10_paired_accuracy"]
            m3, m3l, m3h = m389.loc[r, ["paired_ordering_accuracy", "ci95_low", "ci95_high"]]
        row = dict(quantity=f"paired accuracy {lab}", development_449_nested_oof=dv, dev_ci95_low=dl, dev_ci95_high=dh,
                   development_449_fixed_k64_C10_oof=fx, matched_389_oof=m3, matched_389_ci95_low=m3l, matched_389_ci95_high=m3h)
        for cname in COHORTS:
            v = out[cname]["perf"].get(r)
            row[f"benchmark_{cname}"] = v["paired_ordering_accuracy"] if v else np.nan
            row[f"benchmark_{cname}_ci95_low"] = v["paired_accuracy_ci95_low"] if v else np.nan
            row[f"benchmark_{cname}_ci95_high"] = v["paired_accuracy_ci95_high"] if v else np.nan
        row["benchmark121_minus_development"] = row["benchmark_primary_121"] - dv
        dvb.append(row)
    for c in P["primary"]:
        p, rf = c["processed"], c["reference"]
        if rf == "G0m":
            dsrc = ni5.loc[p]
            dd, dlo, ddec, fam = dsrc.difference, dsrc.adjusted_one_sided_lower, dsrc.noninferiority, "Stage 5B Bonferroni 9"
        else:
            dsrc = fs5.loc[p]
            dd, dlo, ddec, fam = dsrc.difference, dsrc.adjusted_one_sided_lower, dsrc.noninferiority_vs_prefilter, "Stage 5B Bonferroni 3"
        row = dict(quantity=f"difference {c['contrast']}", development_449_nested_oof=dd, development_adjusted_lower=dlo,
                   development_decision=f"{ddec} ({fam})", benchmark_primary_121=c["difference"],
                   benchmark_primary_121_ci95_low=c["ci95_two_sided_low"], benchmark_primary_121_ci95_high=c["ci95_two_sided_high"],
                   benchmark_adjusted_lower=c["bonferroni3_one_sided_lower"], benchmark_decision=f"{c['decision']} (Bonferroni 3)",
                   benchmark121_minus_development=c["difference"] - dd)
        for cname in ("isc_108", "strict_107"):
            cc = [x for x in out[cname]["primary"] if x["contrast"] == c["contrast"]][0]
            row[f"benchmark_{cname}"] = cc["difference"]
            row[f"benchmark_{cname}_ci95_low"], row[f"benchmark_{cname}_ci95_high"] = cc["ci95_two_sided_low"], cc["ci95_two_sided_high"]
        dvb.append(row)
    dvb = pd.DataFrame(dvb)
    dvb["estimate_types"] = ("development: nested-CV out-of-fold predictions (models trained on 4/5 of the 449, hyperparameters selected "
                             "in inner CV; fixed-capacity = k64/C10 column); benchmark: predictions of final models fitted to all 449; "
                             "not pooled; Stage 7A development results not revised")
    tsv(dvb, "development_benchmark_comparison.tsv")
    # ---- independent recalculation from the written prediction file (no refitting)
    rc_ok = independent_recalculation(pdf, common, site_of, ni, perf)
    figures(out, cmp_, dvb)
    return out, ni, perf, el, common, allrep, cmp_, dvb, rc_ok


def independent_recalculation(pdf, common, site_of, ni, perf):
    g = "independent recalculation"
    d = pdf[pdf.participant_id.isin(common)]
    w = d.pivot_table(index=["participant_id", "representation"], columns="condition", values="logit").reset_index()
    w["c"] = np.where(w.movie > w.rest, 1.0, np.where(w.movie == w.rest, 0.5, 0.0))
    acc = w.groupby("representation").c.mean()
    okp = all(abs(acc[r] - perf.set_index("representation").paired_ordering_accuracy[LABEL.get(r, r)]) < 1e-12 for r in REPS if r in acc)
    check("paired accuracy for all representations recomputed from benchmark_predictions.tsv.gz (pandas pivot)", okp, "", g)
    cc = w.pivot(index="participant_id", columns="representation", values="c").loc[common]
    sites = site_of.loc[common].to_numpy()
    rows_ok = []
    for r in ni.itertuples():
        bp = indep_boot_acc(cc[r.processed].to_numpy(), sites, N_BOOT, BENCH_SEED)
        br = indep_boot_acc(cc[r.reference].to_numpy(), sites, N_BOOT, BENCH_SEED)
        lo = float(np.quantile(bp - br, QADJ, method="linear"))
        rows_ok.append(abs(lo - r.bonferroni3_one_sided_lower) < 1e-12 and abs((cc[r.processed] - cc[r.reference]).mean() - r.difference) < 1e-12
                       and (("PASS" if lo > -MARGIN else "NOT ESTABLISHED") == r.decision))
    check("three adjusted lower bounds, differences and decisions recomputed with an independent bootstrap implementation",
          all(rows_ok), "", g)
    from sklearn.metrics import roc_auc_score
    oka = []
    for r in REPS:
        dd = d[d.representation == r]
        if dd.logit.notna().all():
            oka.append(abs(roc_auc_score(dd.label, dd.logit) - perf.set_index("representation").auroc[LABEL.get(r, r)]) < 1e-12)
    check("AUROC recomputed with sklearn from the prediction file", all(oka), "", g)
    bal = d.assign(pred=(d.logit >= 0).astype(int)).groupby(["representation", "label"]).pred.mean().unstack()
    okb = all(abs((bal.loc[r, 1] + 1 - bal.loc[r, 0]) / 2 - perf.set_index("representation").balanced_accuracy[LABEL.get(r, r)]) < 1e-12 for r in REPS)
    check("balanced accuracy at the fixed threshold recomputed from the prediction file", okb, "", g)
    return okp and all(rows_ok) and all(oka) and okb


# ============================================================================ figures
def figures(out, cmp_, dvb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "savefig.dpi": 200})
    fd = DEST / "figures"
    fd.mkdir(exist_ok=True)
    src = []

    def save(fig, name):
        fig.savefig(fd / f"{name}.png", bbox_inches="tight")
        fig.savefig(fd / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    P = out["primary_121"]
    tag = " [SMOKE: development pseudo-benchmark]" if SMOKE else ""
    # 1 development vs benchmark
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(REPS))
    for i, r in enumerate(REPS):
        dv = dvb[dvb.quantity == f"paired accuracy {LABEL.get(r, r)}"].iloc[0]
        ax.errorbar(i - 0.18, dv.development_449_nested_oof, yerr=[[dv.development_449_nested_oof - dv.dev_ci95_low],
                    [dv.dev_ci95_high - dv.development_449_nested_oof]], fmt=MARK[r], mfc="white", color=COL[r], ms=6, capsize=2)
        b = P["perf"][r]
        ax.errorbar(i + 0.18, b["paired_ordering_accuracy"], yerr=[[b["paired_ordering_accuracy"] - b["paired_accuracy_ci95_low"]],
                    [b["paired_accuracy_ci95_high"] - b["paired_ordering_accuracy"]]], fmt=MARK[r], color=COL[r], ms=6, capsize=2)
        src += [dict(figure=1, series="development nested OOF (449)", representation=r, value=dv.development_449_nested_oof,
                     low=dv.dev_ci95_low, high=dv.dev_ci95_high),
                dict(figure=1, series="benchmark final models (121)", representation=r, value=b["paired_ordering_accuracy"],
                     low=b["paired_accuracy_ci95_low"], high=b["paired_accuracy_ci95_high"])]
    ax.set_xticks(x, [LABEL.get(r, r) for r in REPS])
    ax.axhline(0.5, color="#aaaaaa", lw=0.8, ls=":")
    ax.set_ylabel("Paired ordering accuracy")
    ax.plot([], [], "o", mfc="white", color="#444444", label="development 449, nested-CV OOF")
    ax.plot([], [], "o", color="#444444", label="benchmark 121, final models")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Development vs locked benchmark (95% CIs; site-stratified participant bootstrap)" + tag, fontsize=9)
    save(fig, "fig1_development_vs_benchmark")
    # 2 primary NI
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for j, c in enumerate(P["primary"]):
        y = 2 - j
        p = c["processed"]
        ax.plot([c["ci95_two_sided_low"], c["ci95_two_sided_high"]], [y, y], color=COL[p], lw=2, alpha=0.45)
        ax.plot(c["difference"], y, MARK[p], color=COL[p], ms=7)
        ax.plot(c["bonferroni3_one_sided_lower"], y, marker="|", color="#222222", ms=14, mew=2)
        ax.text(max(c["ci95_two_sided_high"], c["difference"]) + 0.004, y, f"{c['decision']}  (adj. lower {c['bonferroni3_one_sided_lower']:+.4f})",
                va="center", fontsize=8)
        src.append(dict(figure=2, series=c["contrast"], value=c["difference"], low=c["ci95_two_sided_low"], high=c["ci95_two_sided_high"],
                        adjusted_lower=c["bonferroni3_one_sided_lower"], decision=c["decision"]))
    ax.axvline(-MARGIN, color="#c0392b", ls="--", lw=1)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_yticks([2, 1, 0], [c["contrast"].replace("G8", "G8/B") for c in P["primary"]])
    ax.set_xlabel("Difference in paired accuracy (processed − reference)")
    lo = min(-0.05, min(c["bonferroni3_one_sided_lower"] for c in P["primary"]) - 0.01)
    hi = max(c["ci95_two_sided_high"] for c in P["primary"]) + 0.09
    ax.set_xlim(lo, hi)
    ax.set_title("Primary noninferiority (margin −0.03; bar = 95% two-sided CI; | = Bonferroni-3 one-sided lower bound)" + tag, fontsize=8)
    save(fig, "fig2_primary_noninferiority")
    # 3 compactness
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for r in REPS:
        row = cmp_[cmp_.representation == LABEL.get(r, r)].iloc[0]
        b = P["perf"][r]
        jit = 10 ** (0.045 * (NATIVE.index(r) - 2)) if r in NATIVE else 1.0     # display-only horizontal spread of overlapping native grids
        for k_, (ax, xv) in enumerate(((axs[0], row.full_grid_samples), (axs[1], row.benchmark_valid_samples_median))):
            if xv != xv:
                continue
            xv = xv * jit
            ax.errorbar(xv, b["paired_ordering_accuracy"], yerr=[[b["paired_ordering_accuracy"] - b["paired_accuracy_ci95_low"]],
                        [b["paired_accuracy_ci95_high"] - b["paired_ordering_accuracy"]]], fmt=MARK[r], color=COL[r], ms=6, capsize=2)
            ax.annotate(LABEL.get(r, r), (xv, b["paired_ordering_accuracy"]), textcoords="offset points",
                        xytext=(-14, {"G0": -22, "G0m": 14, "G4": -22, "G8": 14, "G12": -22}.get(r, 6)) if r in NATIVE else (6, 4),
                        fontsize=7, color=COL[r])
        src.append(dict(figure=3, representation=r, full_grid=row.full_grid_samples, valid_median=row.benchmark_valid_samples_median,
                        value=b["paired_ordering_accuracy"]))
    for ax, t in zip(axs, ("Full-grid spatial samples", "Valid spatial samples per image (median)")):
        ax.set_xscale("log"); ax.set_xlabel(t + "\n(native-grid markers spread horizontally for legibility)")
    axs[0].set_ylabel("Benchmark paired accuracy (121)")
    fig.suptitle("Compactness vs benchmark discrimination (A4: 126 regional features; voxel models: 64 PCA scores)" + tag, fontsize=9)
    save(fig, "fig3_compactness_vs_discrimination")
    # 4 site
    sites = sorted(set(P["sites"]))
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
    wdt = 0.8 / len(REPS)
    for i, r in enumerate(REPS):
        accs, rp, mp_ = [], [], []
        for s in sites:
            ms = P["sites"] == s
            zz = P["Z"][r].reshape(-1, 2)[ms]
            accs.append(float(corr_of(zz.ravel()).mean())); rp.append(float((zz[:, 0] >= 0).mean())); mp_.append(float((zz[:, 1] >= 0).mean()))
            src.append(dict(figure=4, representation=r, site=s, n=int(ms.sum()), value=accs[-1], rest_pred_movie=rp[-1], movie_pred_movie=mp_[-1]))
        xs = np.arange(len(sites)) + (i - len(REPS) / 2 + 0.5) * wdt
        axs[0].bar(xs, accs, wdt * 0.9, color=COL[r], alpha=0.35 if r in ("G0", "G4") else (0.65 if r in ("G8",) else 0.95),
                   label=LABEL.get(r, r))
        axs[1].plot(xs, rp, "v", color=COL[r], ms=4)
        axs[1].plot(xs, mp_, "^", color=COL[r], ms=4)
    ns = {s: int((P["sites"] == s).sum()) for s in sites}
    for ax in axs:
        ax.set_xticks(np.arange(len(sites)), [f"{s.replace('HBNsite', '')}\n(n={ns[s]}{', unseen in training' if s == 'HBNsiteCUNY' else ''})" for s in sites])
    axs[0].set_ylabel("Paired ordering accuracy"); axs[0].set_ylim(0, 1.05)
    axs[0].legend(frameon=False, fontsize=7, ncol=7, loc="upper center", bbox_to_anchor=(1.1, -0.22))
    axs[1].set_ylabel("Proportion predicted Movie (threshold logit 0)"); axs[1].set_ylim(-0.03, 1.03)
    axs[1].plot([], [], "v", color="#444444", label="Rest images"); axs[1].plot([], [], "^", color="#444444", label="Movie images")
    axs[1].legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.32, 0.5))
    fig.suptitle("Site-specific benchmark performance and fixed-threshold behaviour (descriptive)" + tag, fontsize=9)
    save(fig, "fig4_site_performance_thresholds")
    # 5 cohorts
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    style = {"primary_121": ("o", "full", 0), "isc_108": ("s", "none", 0.22), "strict_107": ("D", "none", 0.44)}
    for j, (p, rf) in enumerate(PRIMARY):
        for cname in COHORTS:
            c = [x for x in out[cname]["primary"] if x["processed"] == p and x["reference"] == rf][0]
            mk, fillst, off = style[cname]
            y = 2 - j - off
            ax.plot([c["ci95_two_sided_low"], c["ci95_two_sided_high"]], [y, y], color=COL[p], lw=2 if cname == "primary_121" else 1,
                    alpha=0.6 if cname == "primary_121" else 0.4)
            ax.plot(c["difference"], y, mk, color=COL[p], mfc=COL[p] if fillst == "full" else "white", ms=6)
            src.append(dict(figure=5, cohort=cname, series=c["contrast"], value=c["difference"], low=c["ci95_two_sided_low"],
                            high=c["ci95_two_sided_high"], n=c["n_common"]))
    ax.axvline(-MARGIN, color="#c0392b", ls="--", lw=1); ax.axvline(0, color="#888888", lw=0.8)
    ax.set_yticks([2 - 0.22, 1 - 0.22, -0.22], [f"{p}−{r}" for p, r in PRIMARY])
    for cname in COHORTS:
        mk, fillst, _ = style[cname]
        ax.plot([], [], mk, color="#444444", mfc="#444444" if fillst == "full" else "white",
                label=f"{COHORT_LABEL[cname]} (n={len(out[cname]['ids'])})")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax.set_xlabel("Difference in paired accuracy (95% two-sided CI)")
    ax.set_title("Primary cohort vs overlapping descriptive subsets (not independent replications)" + tag, fontsize=9)
    save(fig, "fig5_primary_vs_sensitivity_cohorts")
    pd.DataFrame(src).to_csv(DEST / "figure_source_data.tsv.gz", sep="\t", index=False)
    check("five figures written (PNG + PDF) with source data", all((fd / f"{n}.{e}").exists() for n in (
        "fig1_development_vs_benchmark", "fig2_primary_noninferiority", "fig3_compactness_vs_discrimination",
        "fig4_site_performance_thresholds", "fig5_primary_vs_sensitivity_cohorts") for e in ("png", "pdf")), "", "D")


# ============================================================================ claims, report, verification
def claims(out, ni):
    P = out["primary_121"]
    C = []
    for c in P["primary"]:
        C.append(dict(claim=f"{c['contrast']}: noninferior within 0.03 paired-accuracy units on the locked 121 benchmark",
                      evidence=f"difference {c['difference']:+.4f}; Bonferroni-3 lower {c['bonferroni3_one_sided_lower']:+.4f}",
                      status="supported (confirmatory)" if c["decision"] == "PASS" else "not established (inconclusive)"
                      if "insufficient" in c["interpretation"] else "not established; evidence consistent with inferiority",
                      scope="primary inferential; conditional on the fitted models"))
    d8 = P["perf"]["D8"]
    C.append(dict(claim="D8 (14,812-voxel full grid) retains Rest/Movie information well above chance in held-out participants",
                  evidence=f"paired accuracy {d8['paired_ordering_accuracy']:.4f} (95% CI {d8['paired_accuracy_ci95_low']:.4f}–{d8['paired_accuracy_ci95_high']:.4f})",
                  status="supported (descriptive)" if d8["paired_accuracy_ci95_low"] > 0.5 else "not supported", scope="descriptive"))
    cons = all(np.sign(x["difference"]) == np.sign(y["difference"]) or abs(x["difference"] - y["difference"]) < 0.02
               for cn in ("isc_108", "strict_107") for x, y in zip(out[cn]["primary"], P["primary"]))
    C.append(dict(claim="Descriptive sensitivity cohorts (108, 107) agree in direction with the primary contrasts",
                  evidence="; ".join(f"{cn}: " + ", ".join(f"{x['contrast']} {x['difference']:+.4f}" for x in out[cn]["primary"]) for cn in ("isc_108", "strict_107")),
                  status="consistent (descriptive)" if cons else "material discrepancy — see report", scope="descriptive; overlapping subsets; not replication"))
    C.append(dict(claim="Generalization to an unseen site (CUNY)", evidence="n = 4 in the 121 (2 in the 107); CUNY absent from training",
                  status="not established (insufficient sample)", scope="descriptive only"))
    C.append(dict(claim="Anatomical A4 superior or inferior to voxel representations", evidence="descriptive comparisons only",
                  status="no formal claim", scope="secondary_comparisons.tsv"))
    C.append(dict(claim="External dataset validation / pristine methodological holdout", evidence="audit 10184263",
                  status="not claimed: locked held-out participant evaluation within HBN with disclosed pilot exposure", scope="framing"))
    C.append(dict(claim="Full-grid compression of D8 relative to the native grid is 902629/14812 = 60.94",
                  evidence="frozen geometry", status="technical fact (not classifier-dimensionality reduction)", scope="technical"))
    df = pd.DataFrame(C)
    tsv(df, "benchmark_claims_registry.tsv")
    return df


def mandatory_verification(state, el, common, ni, out, rc_ok, phase_b_ok):
    g = "§27"
    fz = json.loads((DEST / "approved_methodology_freeze.json").read_text())
    pc = json.loads((DEST / "phase_checksums.json").read_text())
    t_a, s_a = pc["A_freeze"]["recorded"], pc["A_freeze"]["sequence"]
    t_c, s_c = pc.get("C_predictions_before_scoring", {}).get("recorded", ""), pc.get("C_predictions_before_scoring", {}).get("sequence", -1)
    check("historical reserve independence verified (audit 10184263 accepted; manifest checksum)", sha(AUDIT / "audit_manifest.json") == AUDIT_MANIFEST_SHA, "", g)
    check("approved methodology written and checksummed before reserve access", s_a < s_c and t_a <= t_c and pc["A_freeze"]["files"]["approved_methodology_freeze.json"]
          == state["freeze_sha256"] == sha(DEST / "approved_methodology_freeze.json"), f"freeze {t_a} < predictions {t_c}", g)
    check("model artifacts checksummed before reserve access", s_a < pc["B_models"]["sequence"] < s_c and pc["B_models"]["recorded"] <= t_c and
          pc["B_models"]["files"]["final_models.npz"] == sha(DEST / "final_models.npz"), "", g)
    tr = pd.read_csv(DEST / "training_roster.tsv", sep="\t")
    check("all 449 development participants accounted for in training", len(tr) == 449 and roster_sha(tr.participant_id) == IDS["d449"], "", g)
    if not SMOKE:
        check("no development/benchmark overlap", not (set(tr.participant_id) & set(el.participant_id)), "", g)
        check("correct 121 reserve definition", len(el) == 121 and roster_sha(el.participant_id) == IDS["r121"], "", g)
        check("correct nested 108 and 107 subsets", roster_sha(el[el.isc_108].participant_id) == IDS["i108"] and
              roster_sha(el[el.strict_107].participant_id) == IDS["s107"], "", g)
    reg = json.loads((DEST / "final_model_registry.json").read_text())
    nores = reg["training"]["n_participants"] == 449 and reg["training"]["roster_ids_sha256"] == IDS["d449"]
    for item in ("feature eligibility", "imputation", "PCA fitting", "scaling", "hyperparameter selection", "threshold adjustment"):
        check(f"no reserve-based {item} (all parameters fitted on the 449 before reserve access; fixed threshold; no grid)", nores and phase_b_ok, "", g)
    ve = el[el.eligible]
    check("correct frozen spatial transformations, common support and D8 geometry on benchmark inputs",
          bool(ve.common_support_intersection.all() and ve.d8_shape_ok.all() and ve.d8_equals_g12_sampled.all()), "", g)
    check("correct atlas orientation (self-test + physical-coordinate check)", any(v["check"].startswith("corrected atlas") and v["status"] == "PASS" for v in V)
          and any(v["check"].startswith("shared atlas_indexing") and v["status"] == "PASS" for v in V), "", g)
    check("exactly seven final models", reg["n_models"] == 7 and sorted(reg["models"]) == sorted(REPS), "", g)
    check("fixed voxel hyperparameters (k=64, C=10) and A4 C=1", reg["hyperparameters"]["voxel"]["pca_components"] == 64 and
          reg["hyperparameters"]["voxel"]["C"] == 10.0 and reg["hyperparameters"]["A4"]["C"] == 1.0, "", g)
    check("participant pairing (one Rest and one Movie row per participant and representation)",
          pd.read_csv(DEST / "benchmark_predictions.tsv.gz", sep="\t").groupby(["participant_id", "representation"]).label.apply(
              lambda s: sorted(s) == [0, 1]).all(), "", g)
    check("tie handling 0.5 and prespecified family of exactly three; strict boundary; quantile 0.05/3",
          len(ni) == 3 and list(ni.contrast) == [f"{p}-{r}" for p, r in PRIMARY] and abs(QADJ - 0.0166667) < 1e-6
          and all((r.decision == "PASS") == (r.bonferroni3_one_sided_lower > -MARGIN) for r in ni.itertuples()), "", g)
    check("correct secondary sensitivity labelling (no PASS/FAIL in 107/108 tables)",
          all("decision" not in (t := pd.read_csv(DEST / f, sep="\t")).columns and not t.drop(columns=["label"]).isin(["PASS", "NOT ESTABLISHED"]).any().any()
              and t.label.str.contains("descriptive").all() for f in ("nested108_sensitivity.tsv", "nested107_sensitivity.tsv")),
          "no decision column; no PASS/NOT ESTABLISHED values; every row labelled descriptive", g)
    check("no clinical prediction, no new representations, no raw fMRI reprocessing, no outcome values read",
          set(reg["models"]) == set(REPS) and set(pd.read_csv(DEST / "benchmark_predictions.tsv.gz", sep="\t").representation) == set(REPS),
          "inputs: production PSC-SD maps, processing records, frozen rosters/split/ISC plan only", g)
    prot = [ci.COHORT, ci.FOLDS, SPLIT, ci.ISC_PLAN, S5B / "out_of_fold_predictions.tsv.gz", COR / "corrected_out_of_fold_predictions.tsv.gz",
            S7A / "methodology_freeze_proposed.json", S7A / "benchmark_protocol_proposed.json", AUDIT / "participant_exposure.tsv"]
    check("no unauthorized modification of historical artifacts (protected files unchanged during this run)",
          all(sha(p) == state["protected"][str(p)] for p in prot), "", g)
    check("independent recalculation of key metrics from the written prediction file", rc_ok, "", g)


def write_report(out, ni, perf, el, common, cmp_, dvb, cl, peak):
    P = out["primary_121"]
    fz = json.loads((DEST / "approved_methodology_freeze.json").read_text())
    L = [f"# Stage 7 — Locked benchmark evaluation{' (SMOKE: development-only pseudo-benchmark)' if SMOKE else ''}", "",
         f"Job {JOB}. Result directory `{DEST.relative_to(ROOT)}`.", "",
         "**Scope.** This is a locked held-out participant evaluation within HBN, with disclosed historical preprocessing and methodological pilot "
         "exposure (audit 10184263). It is not external dataset validation and not a pristine methodological holdout. All uncertainty is "
         "conditional on the final models fitted to the 449 development participants.", "",
         f"Approved methodology freeze: sha256 `{sha(DEST / 'approved_methodology_freeze.json')}`, frozen {fz['frozen_at']}, written before any reserve image was read.", "",
         "## Cohort and eligibility",
         f"- Intended: {len(el)}. Eligible: {int(el.eligible.sum())}. Common primary cohort (finite G0m, G12, D8): {len(common)}.",
         f"- Exclusions: {el[~el.eligible][['participant_id', 'exclusion_reason']].to_dict('records') or 'none'}.",
         f"- Sites in the common cohort: {pd.Series(P['sites']).value_counts().to_dict()}.",
         f"- Descriptive subsets: ISC-108 n = {len(out['isc_108']['ids'])}; no identified pilot exposure n = {len(out['strict_107']['ids'])}.", "",
         "## Primary noninferiority (121; margin 0.03; Bonferroni 3; 20,000 site-stratified replicates, seed 20268208)",
         "| Contrast | Reference | Processed | Difference | 95% CI (two-sided) | One-sided 95% lower | Bonferroni-3 lower | Decision | Discordant (processed better / reference better) | Ties |",
         "|---|---:|---:|---:|---|---:|---:|---|---|---:|"]
    for r in ni.itertuples():
        L.append(f"| {r.contrast} | {r.reference_paired_accuracy:.4f} | {r.processed_paired_accuracy:.4f} | {r.difference:+.4f} | "
                 f"{r.ci95_two_sided_low:+.4f} to {r.ci95_two_sided_high:+.4f} | {r.one_sided_95_lower:+.4f} | {r.bonferroni3_one_sided_lower:+.4f} | "
                 f"**{r.decision}** ({r.interpretation}) | {r.discordant_participants} ({r.processed_better}/{r.reference_better}) | {r.ties_processed}/{r.ties_reference} |")
    L += ["", "D8 − G0m is interpreted first. The three decisions are reported independently; there is no overall success/failure label.", "",
          "## Performance of all seven representations (121 common cohort; descriptive)",
          "| Representation | Paired accuracy (95% CI) | Ranking loss | AUROC | Balanced accuracy | Sensitivity | Specificity | Predicted Movie | Median margin |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in perf.itertuples():
        L.append(f"| {r.representation} | {r.paired_ordering_accuracy:.4f} ({r.paired_accuracy_ci95_low:.4f}–{r.paired_accuracy_ci95_high:.4f}) | "
                 f"{r.ranking_loss:.4f} | {r.auroc:.4f} | {r.balanced_accuracy:.4f} | {r.sensitivity:.4f} | {r.specificity:.4f} | "
                 f"{r.proportion_predicted_movie:.3f} | {r.median_paired_margin:.3f} |")
    L += ["", "## Descriptive sensitivity cohorts (overlapping, nested; no decisions)", "| Cohort | Contrast | n | Difference | 95% CI | Discordant |", "|---|---|---:|---:|---|---:|"]
    for cn in COHORTS:
        for c in out[cn]["primary"]:
            L.append(f"| {COHORT_LABEL[cn]} | {c['contrast']} | {c['n_common']} | {c['difference']:+.4f} | {c['ci95_two_sided_low']:+.4f} to {c['ci95_two_sided_high']:+.4f} | {c['discordant_participants']} |")
    L += ["", "## Secondary comparisons (descriptive)"]
    for c in P["descriptive"]:
        L.append(f"- {c['contrast']}: {c['difference']:+.4f} (95% CI {c['ci95_two_sided_low']:+.4f} to {c['ci95_two_sided_high']:+.4f}); discordant {c['discordant_participants']}")
    L += ["", "## Site-specific (descriptive; final models trained on RU and CBIC combined; not cross-site transfer)"]
    for s in sorted(set(P["sites"])):
        ms = P["sites"] == s
        L.append(f"- {s} (n = {int(ms.sum())}{'; absent from training; anecdotal' if s == 'HBNsiteCUNY' else ''}): " + ", ".join(
            f"{LABEL.get(r, r)} {corr_of(P['Z'][r].reshape(-1, 2)[ms].ravel()).mean():.3f}" for r in REPS))
    L += ["", "## Compactness", "| Representation | Full grid | Valid samples (median) | Model input features | Classifier dimensions |", "|---|---:|---:|---:|---:|"]
    for r in cmp_.itertuples():
        L.append(f"| {r.representation} | {r.full_grid_samples if r.full_grid_samples == r.full_grid_samples else '—'} | {r.benchmark_valid_samples_median} | {r.model_input_features} | {r.classifier_dimensionality} |")
    L += ["", "The full-grid ratio is 902629/14812 = 60.94. Reducing spatial samples is not the same as reducing classifier dimensionality: every voxel model uses 64 PCA scores.", "",
          "## Claims", *[f"- {r.claim}: **{r.status}** — {r.evidence}" for r in cl.itertuples()], "",
          "## Verification", f"{sum(v['status'] == 'PASS' for v in V)}/{len(V)} checks PASS (see verification.tsv).", "",
          f"Peak RSS {peak:.0f} MB. Runtime {time.time() - T0:.0f} s.", "",
          "After this evaluation: STOP. No refitting, hyperparameter changes, margin or family changes, participant removal, alternative representations, further benchmark evaluations, clinical prediction or Stage 7B."]
    wtext("report.md", "\n".join(L) + "\n")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    tmp = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / "locked_benchmark"
    tmp.mkdir(parents=True, exist_ok=True)
    impl_sha = sha(HERE)
    cfg = dict(experiment=EXPERIMENT, smoke=SMOKE, reps=REPS, k=K, C_vox=C_VOX, C_A4=C_A4, seed=BENCH_SEED, n_boot=N_BOOT,
               margin=MARGIN, alpha=ALPHA, family=PRIMARY, descriptive=DESCRIPTIVE, cohorts=COHORTS, audit=str(AUDIT),
               audit_manifest_sha256=AUDIT_MANIFEST_SHA, sources=dict(S7A=str(S7A), S5B=str(S5B), S2B=str(S2B), COR=str(COR)),
               tolerances=dict(apply=APPLY_TOL, fit=FIT_TOL, a4=A4_TOL))
    cfg_sha = ci.sha_obj(cfg)
    sp = DEST / "state.json"
    if RESUME:
        state = json.loads(sp.read_text())
        check_resume(state, impl_sha, cfg_sha)
        require(state.get("phase_C") != "PASS", "Phase C already completed: no second benchmark look; rerun Phase D only by review")
        log("RESUME", RESUME)
    else:
        require(not sp.exists(), "result directory already has a state file")
        state = dict(implementation_sha256=impl_sha, config_sha256=cfg_sha, jobs=[])
    state["jobs"].append(JOB)
    prot = [ci.COHORT, ci.FOLDS, SPLIT, ci.ISC_PLAN, S5B / "out_of_fold_predictions.tsv.gz", COR / "corrected_out_of_fold_predictions.tsv.gz",
            S7A / "methodology_freeze_proposed.json", S7A / "benchmark_protocol_proposed.json", AUDIT / "participant_exposure.tsv"]
    state.setdefault("protected", {str(p): sha(p) for p in prot})
    ci.atomic_json(sp, state)
    jdump("config.json", dict(cfg, implementation_sha256=impl_sha, config_sha256=cfg_sha, job=JOB))
    log(f"Stage 7 locked benchmark job={JOB} smoke={SMOKE} workers={workers} dest={DEST}")
    synthetic_tests(state)
    require(all(v["status"] == "PASS" for v in V), "synthetic tests failed: " + str([v for v in V if v["status"] != "PASS"]))
    # Phase A
    if state.get("phase_A") != "PASS":
        phase_a(state)
        require(all(v["status"] == "PASS" for v in V if v["group"] == "A"), "Phase A failed — stop before fitting")
        state["phase_A"] = "PASS"; ci.atomic_json(sp, state)
    else:
        require(sha(DEST / "approved_methodology_freeze.json") == state["freeze_sha256"], "freeze changed")
    # Phase B (always rebuilt if not complete; resumes never refit after Phase C)
    bctx = phase_b(state, workers, tmp)
    require(bctx["ok"] and all(v["status"] == "PASS" for v in V if v["group"] == "B"),
            "Phase B verification failed — implementation defect: outputs preserved; stop for review before any reserve access")
    state["phase_B"] = "PASS"; ci.atomic_json(sp, state)
    # Phase C
    phase_c(state, bctx, workers)
    state["phase_C"] = "PASS"; ci.atomic_json(sp, state)
    # Phase D
    out, ni, perf, el, common, allrep, cmp_, dvb, rc_ok = phase_d(state)
    cl = claims(out, ni)
    mandatory_verification(state, el, common, ni, out, rc_ok, bctx["ok"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    vdf = pd.DataFrame(V)
    tsv(vdf, "verification.tsv")
    write_report(out, ni, perf, el, common, cmp_, dvb, cl, peak)
    jdump("bootstrap_configuration.json", dict(replicates=N_BOOT, seed=BENCH_SEED, method="ci.boot_counts site-stratified participants",
                                                quantile="linear", counts_sha256={c: out[c]["Cm_sha"] for c in COHORTS}))
    phase_checksum("D_evaluation", [p for p in sorted(DEST.iterdir()) if p.is_file() and p.name not in
                                    ("phase_checksums.json", "completion.json", "log.txt", "state.json")])
    ok = bool((vdf.status == "PASS").all())
    comp = dict(status="COMPLETE" if ok else "COMPLETE_WITH_FAILURES", job=JOB, smoke=SMOKE, checks=len(vdf), passed=int((vdf.status == "PASS").sum()),
                failed=int((vdf.status != "PASS").sum()), runtime_s=round(time.time() - T0, 1), peak_rss_mb=round(peak, 1),
                implementation_sha256=impl_sha, freeze_sha256=state["freeze_sha256"], models_sha256=state["models_sha256"],
                predictions_sha256=state["predictions_sha256"], report_sha256=sha(DEST / "report.md"),
                outputs={p.name: sha(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name not in ("completion.json", "log.txt")})
    jdump("completion.json", comp)
    state["phase_D"] = "PASS" if ok else "FAIL"; ci.atomic_json(sp, state)
    log(f"done: {comp['passed']}/{comp['checks']} PASS; peak RSS {peak:.0f} MB")
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)

# ---------------------------------------------------------------------------------------------------------------
# Submission (copy-paste):
#   cd /scratch/taosif/HBN_FMRI/analysis/multiscale_information_preservation/stage_7_integrated_evaluation
#   # development-only smoke test (outer-fold-1 pseudo-benchmark; reserve gate closed; *_smoke directory)
#   sbatch --export=ALL,EXPERIMENT_NAME=locked_benchmark_v01,SMOKE=1 slurms/locked_benchmark.slurm
#   # single locked benchmark (4 CPUs, 24 GB, 2 h)
#   sbatch --export=ALL,EXPERIMENT_NAME=locked_benchmark_v01 slurms/locked_benchmark.slurm
#   # resume an interrupted run ONLY before Phase C completed (implementation must be unchanged)
#   sbatch --export=ALL,EXPERIMENT_NAME=locked_benchmark_v01,RESUME=<JOBID> slurms/locked_benchmark.slurm
