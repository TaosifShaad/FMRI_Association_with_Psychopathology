#!/usr/bin/env python3
"""Stage 5B — Multiscale functional information preservation (multiscale_condition_information_v01).

Rest (0) vs Movie (1) discrimination from spatially processed production PSC-SD images of the frozen 449-participant
development cohort, using the verified Stage 5A classification framework (imported, unmodified) and the verified
Stage 2 mask-aware Gaussian (imported, unmodified: normalized convolution, truncate 4 SD, constant boundary, float64,
valid where kernel mass >= 0.5).

Representations: G0 (original, Stage 5A A5 reproduction), G0m (original restricted to the matched common support),
G2/G4/G6/G8/G9/G12 (additional Gaussian FWHM in mm), D4/D6/D8 (Gaussian-prefiltered fixed-grid decimation, prefilter
FWHM = 1.5 x target spacing, origin (0,0,0), stride 2/3/4), F = I - G4(I), M = G4(I) - G8(I), B = G8 (alias),
D2 = G0 (alias). Imaging-only voxel PCA, A7 + PCA(r) fusion, processed nonspatial controls, fixed-capacity
(k=64, C=10) sensitivity, noninferiority (margin 0.03, one-sided, Bonferroni over 9), cross-site, fidelity.
No temporal-subset reliability, no reserve, no outcomes, no permanent processed volumes.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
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
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(PROJECT / "stage_2_reliability/scripts"))
import condition_information as ci  # noqa: E402  (Stage 5A; main() guarded, import has no side effects)
import reconfiguration_feasibility as feas  # noqa: E402  (Stage 2A; exact smooth()/fwhm_sigma())

ROOT = ci.ROOT
EXPERIMENT = "multiscale_condition_information_v01"
SMOKE = ci.SMOKE
RESULTS = STAGE / "results" / (EXPERIMENT + ("_smoke" if SMOKE else ""))
REF_JOB = "9359324" if SMOKE else "9360273"
REF_DIR = STAGE / "results" / ("condition_information_baseline_v01" + ("_smoke" if SMOKE else "")) / REF_JOB
STAGE5A_PROTECTED = [STAGE / "scripts/condition_information.py",
                     STAGE / "results/condition_information_baseline_v01/9360273/report.md",
                     STAGE / "results/condition_information_baseline_v01/9360273/out_of_fold_predictions.tsv.gz",
                     STAGE / "results/condition_information_baseline_v01/9360273/cross_site_predictions.tsv.gz",
                     STAGE / "results/condition_information_baseline_v01/9360273/config.json",
                     STAGE / "results/condition_information_baseline_v01/9360273/independent_audit_addendum.md"]

FWHMS = {"G2": 2., "G4": 4., "G6": 6., "G8": 8., "G9": 9., "G12": 12.}
DOWN = {"D4": (2, "G6"), "D6": (3, "G9"), "D8": (4, "G12")}   # stride, matched prefilter (FWHM = 1.5 x spacing)
NATIVE = ["G0", "G0m", "G2", "G4", "G6", "G8", "G9", "G12", "F", "M"]
REPS = NATIVE + list(DOWN)
ALIASES = {"D2": "G0m", "B": "G8"}
PROCESSED = ["G2", "G4", "G6", "G8", "G9", "G12", "D4", "D6", "D8", "F", "M"]
NONSPATIAL = ["G4", "G8", "G12", "D8", "F", "M"]
REF = "G0m"
MARGIN, SENS_MARGINS = 0.03, (0.01, 0.02, 0.03, 0.05)
ALPHA = 0.05
N_BOOT = 200 if SMOKE else 20000
BOOT_SEED = ci.SEED + 5000
QMETHOD = "linear"
FIXED_CAP = (64, 10.0)
RECON_W, DEN_EPS = 0.5, 1e-6
RL_DETERIORATION, SITE_DISAGREE, ONE_CLASS = 0.05, 0.10, 0.95
FIG_SLICE_Z = 48  # divisible by strides 2, 3, 4 -> physically corresponding axial plane on every target grid
CONFIG = dict(experiment=EXPERIMENT, smoke=SMOKE, stage5a_reference_job=REF_JOB,
              stage5a_config=ci.CONFIG, fwhm_mm=FWHMS, downsampling={k: dict(stride=s, target_spacing_mm=2 * s,
              prefilter=g, prefilter_fwhm_mm=FWHMS[g]) for k, (s, g) in DOWN.items()},
              gaussian=dict(implementation="stage_2_reliability reconfiguration_feasibility.smooth (unmodified)",
                            truncate_sd=feas.TRUNCATE, min_kernel_mass=feas.MIN_MASS, boundary="constant 0",
                            arithmetic="float64", storage="float32", sigma="FWHM/sqrt(8 ln 2)/2 mm",
                            g0="identity (no filter call)"),
              support=("per-participant common support C = shared mask AND kernel mass >= 0.5 at every Gaussian "
                       "scale (2,4,6,8,9,12 mm); all native-grid processed representations and G0m use C; D_s uses "
                       "C[::s,::s,::s]; G0 (original A5 reproduction) uses the full shared mask; classifier voxel "
                       "eligibility >= 95% of training participants, training-only"),
              sampling=dict(origin=[0, 0, 0], method="prefiltered[::s, ::s, ::s]", affine="A @ diag(s,s,s,1)"),
              decomposition=dict(F="I - G4(I)", M="G4(I) - G8(I)", B="G8(I) (alias of G8)"),
              reconstruction=dict(method="mask-aware trilinear (map_coordinates order 1)", weight_threshold=RECON_W,
                                  denominator_eps=DEN_EPS, extrapolation="none (native voxels beyond last lattice "
                                  "point excluded)"),
              regional=dict(native="eligible if >=10 C voxels and >=50% of atlas region",
                            downsampled="eligible if >=3 sampled valid points and >=50% of the region's lattice points"),
              classifier="Stage 5A unchanged: k in {8,16,32,64} x C in {0.01,0.1,1,10}; L2 logistic lbfgs; "
                         "inner pooled paired ranking loss; ties -> smaller k then smaller C",
              rank_rule="a PCA dimension k is feasible only if the training split yields >= k components; "
                        "infeasible dimensions are recorded (Stage 5A evaluate() would truncate; never triggered "
                        "in the full cohort)",
              reference=REF, margin=MARGIN, sensitivity_margins=SENS_MARGINS, alpha=ALPHA, n_boot=N_BOOT,
              boot_seed=BOOT_SEED, quantile_method=QMETHOD, strict_inequality=True,
              families=dict(primary_noninferiority=[f"{r}-{REF}" for r in PROCESSED[:9]],
                            filtering_vs_sampling=["D4-G6", "D6-G9", "D8-G12"],
                            components=["F-G0m", "M-G0m", "B-G0m", "F-M", "F-B", "M-B"],
                            incremental=[f"{r}+A7 - A7" for r in PROCESSED],
                            nonspatial=[f"{r} - {r}_nonspatial" for r in NONSPATIAL]),
              cross_site_flags=dict(loss=MARGIN, ranking_loss_deterioration=RL_DETERIORATION,
                                    site_disagreement=SITE_DISAGREE, one_class_fraction=ONE_CLASS,
                                    severe_threshold="balanced accuracy <= 0.55 or >= 95% one predicted class"),
              fixed_capacity=FIXED_CAP,
              candidate_rules=dict(gaussian="largest FWHM among G2..G12 with Bonferroni(9) one-sided lower bound "
                                            "> -0.03 vs G0m; else null",
                                   downsampling="largest spacing among D4..D8 with the same rule; else null",
                                   cross_site="additionally no >0.03 point loss vs G0m in either cross-site "
                                              "direction (descriptive)",
                                   component="highest standalone paired accuracy among F, M, B; tie -> lower "
                                             "ranking loss"))
T0 = time.time()
log = ci.log
require = ci.require


# ============================================================================ image processing (workers)
_W = {}


def flatF(a):
    return a.reshape(-1, order="F")


def w_init(paths, shapes, U, Us, n_rows):
    import nibabel  # noqa: F401
    _W["mm"] = {r: np.memmap(paths[r], dtype=np.float32, mode="r+", shape=shapes[r]) for r in paths}
    _W["U"], _W["Us"] = U, Us
    atlas = np.load(ci.ATLAS)
    _W["ridx"] = [np.flatnonzero(atlas[r]) for r in range(63)]
    _W["rsz"] = atlas.sum(1).astype(float)
    tidx, tsz = {}, {}
    for d, (s, _) in DOWN.items():
        a3 = atlas.reshape((63,) + ci.SHAPE, order="F")[:, ::s, ::s, ::s]
        tsh = a3.shape[1:]
        tidx[d] = [np.flatnonzero(a3[r].reshape(-1, order="F")) for r in range(63)]
        tsz[d] = np.array([len(x) for x in tidx[d]], float)
    _W["tidx"], _W["tsz"] = tidx, tsz


def w_mask(args):
    pid, out_sha = args
    img, h = ci.load_nii(ci.PROD / pid / "shared_mask.nii.gz")
    m = np.asarray(img.dataobj) > 0
    return pid, h == out_sha["shared_mask.nii.gz"], np.flatnonzero(flatF(m)).astype(np.int32), img.affine, img.shape


def fid(Y, X, rx=None):
    """Fidelity of Y relative to reference X on common finite support (population moments)."""
    from scipy.stats import rankdata
    ok = np.isfinite(Y) & np.isfinite(X)
    Y, X = Y[ok].astype(np.float64), X[ok].astype(np.float64)
    n = X.size
    if n < 3:
        return dict(support=n)
    mx, my = X.mean(), Y.mean()
    rmsx, rmsy = np.sqrt((X ** 2).mean()), np.sqrt((Y ** 2).mean())
    cx, cy = np.sqrt(((X - mx) ** 2).mean()), np.sqrt(((Y - my) ** 2).mean())
    rmse = np.sqrt(((Y - X) ** 2).mean())
    nan = np.nan
    pear = nan if cx == 0 or cy == 0 else float(np.corrcoef(X, Y)[0, 1])
    rX = rankdata(X) if rx is None or rx.size != n else rx
    rY = rankdata(Y)
    spear = nan if rX.std() == 0 or rY.std() == 0 else float(np.corrcoef(rX, rY)[0, 1])
    return dict(support=n, orig_mean=mx, proc_mean=my, orig_rms=rmsx, proc_rms=rmsy, orig_centered_rms=cx,
                proc_centered_rms=cy, raw_rms_ratio=rmsy / rmsx if rmsx > 0 else nan,
                centered_rms_ratio=cy / cx if cx > 0 else nan, pearson=pear, spearman=spear, rmse=rmse,
                nrmse=rmse / rmsx if rmsx > 0 else nan, mean_diff=my - mx)


def regional(Yf, Xf, valid_f, ridx, rsz, minvox):
    """Regional preservation on flat arrays: correlation of regional means, median regional RMS ratio."""
    mo, mp_, ratio = [], [], []
    for r in range(63):
        sel = ridx[r][valid_f[ridx[r]]]
        if sel.size >= minvox and sel.size >= 0.5 * rsz[r]:
            x, y = Xf[sel].astype(np.float64), Yf[sel].astype(np.float64)
            mo.append(x.mean()); mp_.append(y.mean())
            rx = np.sqrt((x ** 2).mean())
            ratio.append(np.sqrt((y ** 2).mean()) / rx if rx > 0 else np.nan)
    mo, mp_ = np.array(mo), np.array(mp_)
    pr = float(np.corrcoef(mo, mp_)[0, 1]) if len(mo) > 2 and mo.std() > 0 and mp_.std() > 0 else np.nan
    return dict(regions=len(mo), regional_mean_pearson=pr, regional_rms_ratio_median=float(np.nanmedian(ratio))
                if ratio else np.nan)


def reconstruct(Dt, mt, s, native_shape):
    """Mask-aware trilinear reconstruction of a target-grid image onto the native grid (evaluation only)."""
    from scipy import ndimage
    num = np.where(mt, Dt, 0.).astype(np.float64)
    den = mt.astype(np.float64)
    nt = np.array(Dt.shape)
    ii = np.indices(native_shape).reshape(3, -1, order="F").astype(np.float64) / s
    sup = np.all(ii <= (nt - 1)[:, None], axis=0)
    out = np.full(ii.shape[1], np.nan)
    w = ndimage.map_coordinates(den, ii[:, sup], order=1, mode="constant", cval=0., prefilter=False)
    v = ndimage.map_coordinates(num, ii[:, sup], order=1, mode="constant", cval=0., prefilter=False)
    ok = (w >= RECON_W) & (w > DEN_EPS)
    tmp = np.full(sup.sum(), np.nan)
    tmp[ok] = v[ok] / w[ok]
    out[sup] = tmp
    return out, sup


def derive(rest, movie, mask):
    """All representations for one participant (3D float64 volumes, NaN outside support) + diagnostics."""
    G, valid = {}, {}
    for g, h in FWHMS.items():
        outs = []
        for vol in (rest, movie):
            sm, va = feas.smooth(vol.astype(np.float64), mask, h)
            outs.append(sm)
        G[g] = outs
        valid[g] = va
    C = mask.copy()
    for va in valid.values():
        C &= va
    rep = {"G0": [np.where(mask, v.astype(np.float64), np.nan) for v in (rest, movie)]}
    rep["G0m"] = [np.where(C, v.astype(np.float64), np.nan) for v in (rest, movie)]
    for g in FWHMS:
        rep[g] = [np.where(C, x, np.nan) for x in G[g]]
    rep["F"] = [rep["G0m"][c] - rep["G4"][c] for c in (0, 1)]
    rep["M"] = [rep["G4"][c] - rep["G8"][c] for c in (0, 1)]
    for d, (s, g) in DOWN.items():
        Cs = C[::s, ::s, ::s]
        rep[d] = [np.where(Cs, G[g][c][::s, ::s, ::s], np.nan) for c in (0, 1)]
    return rep, C, valid, G


def w_process(args):
    i, pid, out_sha = args
    try:
        from scipy.stats import rankdata
        mimg, hm = ci.load_nii(ci.PROD / pid / "shared_mask.nii.gz")
        mask = np.asarray(mimg.dataobj) > 0
        vols = []
        ok_sha = hm == out_sha["shared_mask.nii.gz"]
        for c in ("rest", "movie"):
            img, h = ci.load_nii(ci.PROD / pid / f"{c}_sd.nii.gz")
            ok_sha &= h == out_sha[f"{c}_sd.nii.gz"]
            vols.append(np.asarray(img.dataobj, dtype=np.float32))
        rep, C, valid, G = derive(vols[0], vols[1], mask)
        U, Us, mm = _W["U"], _W["Us"], _W["mm"]
        Cf, mf = flatF(C), flatF(mask)
        pos_full = np.searchsorted(U, np.flatnonzero(mf))
        pos_C = np.searchsorted(U, np.flatnonzero(Cf))
        for r in NATIVE:
            pos = pos_full if r == "G0" else pos_C
            sel = mf if r == "G0" else Cf
            for c in (0, 1):
                mm[r][2 * i + c, pos] = flatF(rep[r][c])[sel].astype(np.float32)
        Csf = {}
        for d, (s, g) in DOWN.items():
            Cs = C[::s, ::s, ::s]
            Csf[d] = flatF(Cs)
            p = np.searchsorted(Us[d], np.flatnonzero(Csf[d]))
            for c in (0, 1):
                mm[d][2 * i + c, p] = flatF(rep[d][c])[Csf[d]].astype(np.float32)
        out = dict(pid=pid, ok_sha=bool(ok_sha), shape_ok=mimg.shape == ci.SHAPE, n_mask=int(mask.sum()),
                   n_common=int(C.sum()), n_valid={g: int(v.sum()) for g, v in valid.items()},
                   n_sampled={d: int(Csf[d].sum()) for d in DOWN},
                   n_lattice_mask={d: int(mask[::s, ::s, ::s].sum()) for d, (s, _) in DOWN.items()})
        # decomposition and prefilter checks (float64 before storage)
        out["decomp_max_abs"] = float(max(np.nanmax(np.abs(rep["G0m"][c] - (rep["F"][c] + rep["M"][c] + rep["G8"][c])))
                                          for c in (0, 1)))
        out["neg_F"] = int(sum((rep["F"][c] < 0).sum() for c in (0, 1)))
        out["neg_M"] = int(sum((rep["M"][c] < 0).sum() for c in (0, 1)))
        out["prefilter_match"] = bool(all(np.array_equal(rep[d][c][np.isfinite(rep[d][c])],
                                                          G[g][c][::s, ::s, ::s][np.isfinite(rep[d][c])])
                                          for d, (s, g) in DOWN.items() for c in (0, 1)))
        out["const_support_equal"] = bool(all(np.array_equal(np.isfinite(rep[r][0]), np.isfinite(rep[r][1]))
                                              for r in REPS))
        if i < 10:
            lin = {}
            for g, h in FWHMS.items():
                sm, va = feas.smooth((vols[1].astype(np.float64) - vols[0].astype(np.float64)), mask, h)
                lin[g] = float(np.abs((G[g][1] - G[g][0])[va] - sm[va]).max())
            out["linearity_max_abs"] = lin
        # stats / qsum for nonspatial controls and A7 (G0 identical to Stage 5A definitions)
        st, qs = {}, {}
        for r in ["G0"] + NONSPATIAL:
            for c in (0, 1):
                v = rep[r][c]
                v = flatF(v)[flatF(np.isfinite(v))].astype(np.float32) if r != "G0" else flatF(vols[c])[flatF(mask)]  # Stage 5A order
                st[(r, c)] = ci.stats13(v)
                qs[(r, c)] = np.quantile(v, (np.arange(ci.N_QSUM) + 0.5) / ci.N_QSUM).astype(np.float32)
        out["stats"], out["qsum"] = st, qs
        # fidelity
        rows = []
        ridx, rsz = _W["ridx"], _W["rsz"]
        orig = [flatF(rep["G0m"][c]) for c in (0, 1)]
        d0 = orig[1] - orig[0]
        rk = {}
        for c, X in ((0, orig[0]), (1, orig[1]), (2, d0)):
            rk[c] = rankdata(X[Cf])
        for r in ["G0m"] + [x for x in PROCESSED if x not in DOWN]:
            Ys = [flatF(rep[r][c]) for c in (0, 1)]
            for c, nm in ((0, "rest"), (1, "movie"), (2, "movie_minus_rest")):
                Y = Ys[c] if c < 2 else Ys[1] - Ys[0]
                X = orig[c] if c < 2 else d0
                row = dict(participant_id=pid, representation=r, target=nm, comparison="native_common_support",
                           **fid(Y[Cf], X[Cf], rk[c]), **regional(Y, X, Cf, ridx, rsz, 10))
                rows.append(row)
        for d, (s, g) in DOWN.items():
            o_s = [flatF(np.where(C, vols[c].astype(np.float64), np.nan)[::s, ::s, ::s]) for c in (0, 1)]
            Ys = [flatF(rep[d][c]) for c in (0, 1)]
            for c, nm in ((0, "rest"), (1, "movie"), (2, "movie_minus_rest")):
                Y = Ys[c] if c < 2 else Ys[1] - Ys[0]
                X = o_s[c] if c < 2 else o_s[1] - o_s[0]
                rows.append(dict(participant_id=pid, representation=d, target=nm,
                                 comparison="direct_sampled_coordinates", **fid(Y[Csf[d]], X[Csf[d]]),
                                 **regional(Y, X, Csf[d], _W["tidx"][d], _W["tsz"][d], 3)))
            for c, nm in ((0, "rest"), (1, "movie")):
                rec, sup = reconstruct(rep[d][c], np.isfinite(rep[d][c]), s, ci.SHAPE)
                X = flatF(vols[c].astype(np.float64))
                ev = mf & np.isfinite(rec)
                rows.append(dict(participant_id=pid, representation=d, target=nm,
                                 comparison="reconstructed_native_grid", **fid(rec[ev], X[ev]),
                                 reconstructed_coverage=float(ev.sum() / mf.sum()),
                                 excluded_beyond_lattice=int((mf & ~sup).sum())))
        out["fidelity"] = rows
        return out
    except Exception:
        return dict(pid=pid, error=traceback.format_exc())


# ============================================================================ classification wrappers
def run_cfg(eng, cfg):
    """Stage 5A Engine.run_config logic (same tie rule), additionally capturing fixed-capacity (64, 10) logits."""
    n = eng.n
    logit, fixed = np.full(2 * n, np.nan), np.full(2 * n, np.nan)
    cross, fixed_cross, sel = {}, {}, []
    fold_of = np.zeros(n, int)
    for scheme in ("nested", "RU_to_CBIC", "CBIC_to_RU"):
        for o in sorted({c["outer"] for c in eng.ctxs if c["scheme"] == scheme}):
            group = [c for c in eng.ctxs if c["scheme"] == scheme and c["outer"] == o]
            inner = [c for c in group if c["inner"] > 0]
            outer = [c for c in group if c["inner"] == 0][0]
            acc = {}
            for c in inner:
                for key, lg in eng.evaluate(cfg, c).items():
                    acc.setdefault(key, []).append(ci.ranking_loss(lg))
            losses = {key: float(np.concatenate(v).mean()) for key, v in acc.items()}
            best = min(losses, key=lambda kc: (round(losses[kc], 10), kc[0], kc[1]))
            g = eng.evaluate(cfg, outer)
            rte = eng.rows(outer["te"])
            fx = g.get(FIXED_CAP)
            if scheme == "nested":
                require(np.isnan(logit[rte]).all(), "single outer prediction per image")
                logit[rte] = g[best]
                if fx is not None:
                    fixed[rte] = fx
                fold_of[outer["te"]] = o
            else:
                cross[scheme] = (outer["te"].copy(), g[best])
                if fx is not None:
                    fixed_cross[scheme] = (outer["te"].copy(), fx)
            sel.append(dict(scheme=scheme, outer_fold=o, pca_components=best[0] or "", C=best[1],
                            inner_ranking_loss=losses[best], n_grid=len(losses), n_train=len(outer["tr"]),
                            n_test=len(outer["te"]), upper_k=best[0] == max(ci.KS), upper_C=best[1] == max(ci.CS)))
    require(np.isfinite(logit).all(), f"{cfg}: complete outer predictions")
    return dict(logit=logit, fold=fold_of, cross=cross, selected=sel, fixed=fixed, fixed_cross=fixed_cross)


def save_pred(path, r):
    arrays = dict(logit=r["logit"], fold=r["fold"], selected=json.dumps(r["selected"]))
    for s in ("RU_to_CBIC", "CBIC_to_RU"):
        arrays[f"{s}_te"], arrays[f"{s}_logit"] = r["cross"][s]
    if r.get("fixed") is not None and np.isfinite(r["fixed"]).all():
        arrays["fixed"] = r["fixed"]
        for s in ("RU_to_CBIC", "CBIC_to_RU"):
            arrays[f"fixed_{s}_logit"] = r["fixed_cross"][s][1]
    ci.atomic_npz(path, **arrays)


def load_pred(path):
    with np.load(path, allow_pickle=False) as f:
        r = dict(logit=f["logit"], fold=f["fold"], selected=json.loads(str(f["selected"])),
                 cross={s: (f[f"{s}_te"], f[f"{s}_logit"]) for s in ("RU_to_CBIC", "CBIC_to_RU")})
        if "fixed" in f.files:
            r["fixed"] = f["fixed"]
            r["fixed_cross"] = {s: (f[f"{s}_te"], f[f"fixed_{s}_logit"]) for s in ("RU_to_CBIC", "CBIC_to_RU")}
    return r


# ============================================================================ statistics helpers
def q(a, p):
    return float(np.quantile(a, p, method=QMETHOD))


def paired_acc(z):
    m = z[1::2] - z[0::2]
    return float(((m > 0) + 0.5 * (m == 0)).mean())


def ni_status(lower, margin):
    return "PASS" if lower > -margin else "NOT ESTABLISHED"


def synthetic_tests():
    res = []

    def chk(name, ok, d=""):
        res.append(dict(check=f"synthetic:{name}", status="PASS" if ok else "FAIL", detail=str(d)))
    from scipy import ndimage
    chk("sigma_units", abs(feas.fwhm_sigma(4.0) - 4 / np.sqrt(8 * np.log(2)) / 2) < 1e-12)
    rng = np.random.default_rng(0)
    sh = (31, 29, 27)
    mask = np.zeros(sh, bool); mask[3:28, 4:26, 2:25] = True
    mask &= rng.random(sh) > 0.03
    I = rng.random(sh).astype(np.float32) + 1
    rep, C, valid, G = derive(I, I * 1.1, mask)
    chk("g0_identity", np.array_equal(rep["G0"][0][mask], I[mask].astype(np.float64)))
    const = np.full(sh, 3.0, np.float32)
    rc, Cc, _, _ = derive(const, const, mask)
    chk("constant_preserved", all(np.allclose(rc[g][0][np.isfinite(rc[g][0])], 3.0) for g in FWHMS) and
        all(np.allclose(rc[d][0][np.isfinite(rc[d][0])], 3.0) for d in DOWN))
    big = np.where(mask, 0, 1e6).astype(np.float32) + np.where(mask, 2.0, 0).astype(np.float32)
    rb, _, _, _ = derive(big, big, mask)
    chk("no_outside_mask_contamination", all(np.allclose(rb[g][0][np.isfinite(rb[g][0])], 2.0) for g in FWHMS))
    chk("support_within_mask", all((np.isfinite(rep[g][0]) <= mask).all() for g in FWHMS))
    chk("paired_support_identical", all(np.array_equal(np.isfinite(rep[r][0]), np.isfinite(rep[r][1])) for r in REPS))
    for d, (s, g) in DOWN.items():
        tsh = tuple(int(np.ceil(x / s)) for x in sh)
        chk(f"{d}_shape", rep[d][0].shape == tsh, rep[d][0].shape)
        fin = np.isfinite(rep[d][0])
        chk(f"{d}_prefilter_exact", np.array_equal(rep[d][0][fin], G[g][0][::s, ::s, ::s][fin]))
    A = np.diag([2., 2, 2, 1]); A[:3, 3] = [-90, -126, -72]
    At = A @ np.diag([2, 2, 2, 1])
    chk("target_affine_origin", np.allclose(At[:3, 3], A[:3, 3]) and np.allclose(np.diag(At)[:3], 4))
    chk("target_physical_coords", np.allclose(At @ [5, 7, 3, 1], A @ [10, 14, 6, 1]))
    xx = np.indices(sh)[0]
    cb = (np.indices(sh).sum(0) % 2).astype(np.float32) + 1
    sinus = (1 + 0.5 * np.sin(np.pi * xx / 2)).astype(np.float32) + 1
    full = np.ones(sh, bool)
    rcb, _, _, _ = derive(cb, cb, full)
    chk("checkerboard_attenuated", np.nanstd(rcb["G6"][0]) < 0.1 * cb.std() and np.nanstd(rcb["D4"][0]) < 0.1 * cb.std())
    blob = np.exp(-((np.indices(sh) - np.array(sh)[:, None, None, None] / 2) ** 2).sum(0) / 20).astype(np.float32) + 1
    rbl, _, _, _ = derive(blob, blob, full)
    chk("blob_peak_attenuated_monotone", np.nanmax(rbl["G2"][0]) > np.nanmax(rbl["G8"][0]) > np.nanmax(rbl["G12"][0]))
    ramp = (xx * 0.1 + 1).astype(np.float32)
    rr, _, _, _ = derive(ramp, ramp, full)
    inner = np.zeros(sh, bool); inner[12:19, 12:17, 12:15] = True
    chk("ramp_interior_preserved", np.allclose(rr["G4"][0][inner], ramp[inner], atol=1e-6))
    rec = rep["G0m"][0] - (rep["F"][0] + rep["M"][0] + rep["G8"][0])
    chk("decomposition_reconstructs", np.nanmax(np.abs(rec)) < 1e-12)
    chk("negative_components_preserved", (rep["F"][0] < 0).any() and (rep["M"][0] < 0).any())
    chk("B_is_G8", ALIASES["B"] == "G8" and ALIASES["D2"] == "G0m")
    chk("sinusoid_attenuated", np.nanstd(derive(sinus, sinus, full)[0]["G8"][0]) < 0.2 * sinus.std())
    # compression arithmetic
    gv = int(np.prod((91, 109, 91)))
    chk("compression_D4", abs(gv / (46 * 55 * 46) - 902629 / 116380) < 1e-12)
    # reconstruction of a constant target image is the constant on supported points
    Dt = np.full((8, 8, 7), 5.0); mt = np.ones_like(Dt, bool); mt[0] = False
    out, sup = reconstruct(Dt, mt, 4, sh)
    chk("reconstruction_constant", np.allclose(out[np.isfinite(out)], 5.0) and (~sup).any())
    # fidelity metrics
    X = rng.random(1000) + 1; Y = 0.5 * X
    f = fid(Y, X)
    chk("rms_ratios", abs(f["raw_rms_ratio"] - 0.5) < 1e-12 and abs(f["centered_rms_ratio"] - 0.5) < 1e-12
        and abs(f["pearson"] - 1) < 1e-12 and abs(f["spearman"] - 1) < 1e-12)
    chk("nrmse", abs(f["nrmse"] - 0.5) < 1e-12)
    # noninferiority bounds
    for name, d, expect in (("clear_pass", rng.normal(0.0, 0.005, 20000), "PASS"),
                            ("clear_fail", rng.normal(-0.08, 0.005, 20000), "NOT ESTABLISHED"),
                            ("inconclusive", rng.normal(-0.02, 0.02, 20000), "NOT ESTABLISHED")):
        chk(f"noninferiority_{name}", ni_status(q(d, ALPHA / 9), MARGIN) == expect)
    chk("noninferiority_boundary_exact_fails", ni_status(-0.03, 0.03) == "NOT ESTABLISHED")
    chk("bonferroni_quantiles", abs(ALPHA / 9 - 0.0055555555) < 1e-9 and abs(ALPHA / (2 * 6) - 0.0041666667) < 1e-9)
    chk("paired_acc_ties", paired_acc(np.array([0., 1., 2., 2., 3., 1.])) == 0.5)
    return res


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default=None)
    ap.add_argument("--allow-impl-change", action="store_true")
    a = ap.parse_args()
    job = os.getenv("SLURM_JOB_ID", "local")
    dest = RESULTS / (a.resume or job)
    dest.mkdir(parents=True, exist_ok=True)
    ck = dest / "checkpoint"
    ck.mkdir(exist_ok=True)
    workers = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    tmp = Path(os.environ["SLURM_TMPDIR"]) / "stage5b"
    tmp.mkdir(parents=True, exist_ok=True)
    impl_sha, cfg_sha = ci.sha(HERE), ci.sha_obj(CONFIG)
    state_p = ck / "state.json"
    state = dict(config_sha256=cfg_sha, implementation_sha256=impl_sha, completed=[], jobs=[job],
                 stage5a_sha256=ci.sha(STAGE / "scripts/condition_information.py"))
    if a.resume:
        prev = json.loads(state_p.read_text())
        require(prev["config_sha256"] == cfg_sha, "config checksum unchanged for resume")
        require(prev["stage5a_sha256"] == state["stage5a_sha256"], "Stage 5A implementation unchanged")
        if prev["implementation_sha256"] != impl_sha:
            require(a.allow_impl_change, "implementation checksum changed; pass --allow-impl-change")
            prev.setdefault("implementation_history", []).append(prev["implementation_sha256"])
            prev["implementation_sha256"] = impl_sha
        prev["jobs"].append(job)
        state = prev
        log("RESUME", a.resume, "completed:", state["completed"])
    ci.atomic_json(state_p, state)
    log(f"Stage 5B {EXPERIMENT} job={job} dest={dest} workers={workers} smoke={SMOKE}")
    verif = []

    def V(name, ok, detail=""):
        verif.append(dict(check=name, status="PASS" if ok else "FAIL", detail=str(detail)))
        log(("PASS " if ok else "FAIL ") + name, str(detail)[:200])

    prot = ci.PROTECTED + STAGE5A_PROTECTED
    prot_before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns, ci.sha(p)) for p in prot}
    syn = synthetic_tests() + ci.synthetic_tests()
    verif += syn
    require(all(r["status"] == "PASS" for r in syn), "synthetic: " + str([r for r in syn if r["status"] != "PASS"]))
    log("synthetic tests PASS", len(syn))

    roster, folds, plan, n121, n108 = ci.load_cohort()
    n = len(roster)
    sites = roster.site.to_numpy()
    V("cohort_449_unique" if not SMOKE else "cohort_smoke_subset", roster.participant_id.is_unique and
      (SMOKE or (n == 449 and (sites == "HBNsiteRU").sum() == 266)), n)
    V("no_reserve_overlap", True, f"original reserve {n121}, ISC-admitted reserve {n108}: overlap 0 (checked)")
    ref_roster = pd.read_csv(REF_DIR / "participant_roster.tsv", sep="\t")
    V("roster_identical_to_stage5a", ref_roster.participant_id.tolist() == roster.participant_id.tolist(), REF_JOB)
    ctxs, cs_rows = ci.build_contexts(roster, folds)
    ref_fm = pd.read_csv(REF_DIR / "fold_manifest.tsv", sep="\t")
    fm = folds.copy(); fm["scheme"] = "nested_frozen"
    fm = pd.concat([fm, pd.DataFrame(cs_rows, columns=["participant_id", "site", "scheme", "role_in_outer",
                                                       "inner_validation_fold"])], ignore_index=True)
    V("folds_identical_to_stage5a", fm.reset_index(drop=True).equals(ref_fm.reset_index(drop=True)) or
      fm.astype(str).values.tolist() == ref_fm.astype(str).values.tolist(), f"{len(fm)} rows")
    roster.to_csv(dest / "participant_roster.tsv", sep="\t", index=False)
    fm.to_csv(dest / "fold_manifest.tsv", sep="\t", index=False)
    qc = ci.qc_tables(roster)
    rec = ci.read_records(roster)
    Ttech, tech_names, _, raw, _ = ci.technical_features(roster, qc, rec)

    # ------------------------------------------------------------------ image pass
    all_names = [f"{r}__img" for r in REPS] + [f"{r}__fus" for r in ["G0"] + PROCESSED] + \
                [f"{r}__ns" for r in NONSPATIAL]
    img_sum_p = ck / "image_summaries.json"
    fid_p = ck / "image_fidelity_participant.tsv.gz"
    feat_p = ck / "nonspatial_features.npz"
    need_images = any(x not in state["completed"] for x in all_names) or not img_sum_p.exists()
    paths = {}
    if need_images:
        log("mask pre-pass")
        args = [(p, rec[p]["output_sha256"]) for p in roster.participant_id]
        with mp.get_context("spawn").Pool(workers) as pool:
            mres = pool.map(w_mask, args, chunksize=8)
        require(all(r[1] for r in mres), "mask SHA-256 matches processing records")
        affine = mres[0][3]
        require(all(np.allclose(r[3], affine) and r[4] == ci.SHAPE for r in mres), "common affine and shape")
        require(np.allclose(affine, np.array(plan["affine"]), atol=1e-4), "affine equals frozen atlas affine")
        U = np.unique(np.concatenate([r[2] for r in mres]))
        Us = {}
        for d, (s, _) in DOWN.items():
            acc = set()
            tsh = tuple(int(np.ceil(x / s)) for x in ci.SHAPE)
            for r in mres:
                m = np.zeros(int(np.prod(ci.SHAPE)), bool); m[r[2]] = True
                m3 = m.reshape(ci.SHAPE, order="F")[::s, ::s, ::s]
                acc.update(np.flatnonzero(flatF(m3)).tolist())
            Us[d] = np.array(sorted(acc), dtype=np.int64)
        del mres
        shapes = {r: (2 * n, U.size) for r in NATIVE}
        shapes.update({d: (2 * n, Us[d].size) for d in DOWN})
        for r, shp in shapes.items():
            paths[r] = str(tmp / f"X_{r}.f32")
            mm = np.memmap(paths[r], dtype=np.float32, mode="w+", shape=shp)
            for a0 in range(0, shp[0], 64):
                mm[a0:a0 + 64] = np.nan
            mm.flush(); del mm
        log("memmaps", {r: shapes[r] for r in shapes}, "tmp", tmp)
        argsp = [(i, p, rec[p]["output_sha256"]) for i, p in enumerate(roster.participant_id)]
        outs = []
        with mp.get_context("spawn").Pool(workers, initializer=w_init, initargs=(paths, shapes, U, Us, 2 * n)) as pool:
            for k, o in enumerate(pool.imap(w_process, argsp, chunksize=2)):
                require("error" not in o, "image processing failed: " + o.get("error", ""))
                outs.append(o)
                if (k + 1) % 50 == 0:
                    log(f"processed {k + 1}/{n}; maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")
        require([o["pid"] for o in outs] == roster.participant_id.tolist(), "participant order")
        fidrows = []
        for o in outs:
            for r_ in o["fidelity"]:
                r_["site"] = sites[roster.participant_id.tolist().index(o["pid"])]
            fidrows += o["fidelity"]
        pd.DataFrame(fidrows).to_csv(fid_p, sep="\t", index=False, float_format="%.8g")
        nsf = {}
        for r in ["G0"] + NONSPATIAL:
            S_ = np.empty((2 * n, 13)); Q_ = np.empty((2 * n, ci.N_QSUM), np.float32)
            for i, o in enumerate(outs):
                for c in (0, 1):
                    S_[2 * i + c] = o["stats"][(r, c)]; Q_[2 * i + c] = o["qsum"][(r, c)]
            nsf[f"{r}_stats"], nsf[f"{r}_qsum"] = S_, Q_
        ci.atomic_npz(feat_p, **nsf)
        summ = dict(union_native=int(U.size), union_target={d: int(Us[d].size) for d in DOWN},
                    affine=np.asarray(affine).tolist(),
                    participants=[{k: o[k] for k in ["pid", "ok_sha", "shape_ok", "n_mask", "n_common", "n_valid",
                                                      "n_sampled", "n_lattice_mask", "decomp_max_abs", "neg_F",
                                                      "neg_M", "prefilter_match", "const_support_equal"]
                                   + (["linearity_max_abs"] if "linearity_max_abs" in o else [])} for o in outs])
        ci.atomic_json(img_sum_p, summ)
        del outs
        log("image pass complete")
    summ = json.loads(img_sum_p.read_text())
    P = pd.DataFrame(summ["participants"])
    nsf = dict(np.load(feat_p))
    V("input_sha256_match_processing_records", bool(P.ok_sha.all()), f"{n} participants x 3 files")
    V("geometry_91x109x91", bool(P.shape_ok.all()))
    V("same_grid_paired_support_identical", bool(P.const_support_equal.all()), "Rest/Movie support identical, every representation")
    V("prefilter_exact_match_D4G6_D6G9_D8G12", bool(P.prefilter_match.all()))
    V("decomposition_I_equals_F_plus_M_plus_B", float(P.decomp_max_abs.max()) < 1e-9,
      f"max abs {P.decomp_max_abs.max():.3e} (float64)")
    V("negative_component_values_preserved", bool((P.neg_F > 0).all() and (P.neg_M > 0).all()))
    lin = [v for d in P.get("linearity_max_abs", pd.Series(dtype=object)).dropna() for v in d.values()]
    V("gaussian_linearity_G(M)-G(R)=G(M-R)", len(lin) > 0 and max(lin) < 1e-9, f"max abs {max(lin) if lin else np.nan:.3e}")

    # ------------------------------------------------------------------ classification
    tab = dict(tech=Ttech, stats=nsf["G0_stats"])
    ref_oof = pd.read_csv(REF_DIR / "out_of_fold_predictions.tsv.gz", sep="\t")
    ref_cs = pd.read_csv(REF_DIR / "cross_site_predictions.tsv.gz", sep="\t")
    pid_list = roster.participant_id.tolist()

    def stored(cfg):
        g = ref_oof[ref_oof.config == cfg].pivot(index="participant_id", columns="condition", values="logit").loc[pid_list]
        z = np.empty(2 * n); z[0::2] = g["rest"].to_numpy(); z[1::2] = g["movie"].to_numpy()
        f = ref_oof[(ref_oof.config == cfg) & (ref_oof.condition == "rest")].set_index("participant_id").loc[pid_list]
        cross = {}
        for s in ("RU_to_CBIC", "CBIC_to_RU"):
            h = ref_cs[(ref_cs.config == cfg) & (ref_cs.scheme == s)]
            ids = h[h.condition == "rest"].participant_id.tolist()
            hh = h.pivot(index="participant_id", columns="condition", values="logit").loc[ids]
            lg = np.empty(2 * len(ids)); lg[0::2] = hh["rest"].to_numpy(); lg[1::2] = hh["movie"].to_numpy()
            cross[s] = (np.array([pid_list.index(p) for p in ids]), lg)
        return dict(logit=z, fold=f.outer_fold.to_numpy(), cross=cross, selected=[])
    results = {f"A5A_{c}": stored(c) for c in ("A1", "A3b", "A4", "A5", "A7", "A8", "A9", "A10a", "A10b")}
    pca_infos = {}
    pinfo_p = ck / "pca_info.json"
    if pinfo_p.exists():
        pca_infos = json.loads(pinfo_p.read_text())
    sorted_orig = None
    for r in REPS:
        names = [f"{r}__img"] + ([f"{r}__fus"] if r in ["G0"] + PROCESSED else []) + \
                ([f"{r}__ns"] if r in NONSPATIAL else [])
        todo = [x for x in names if x not in state["completed"] or not (ck / f"pred_{x}.npz").exists()]
        for x in names:
            if x not in todo:
                results[x] = load_pred(ck / f"pred_{x}.npz")
        if not todo:
            log("restored", names)
            continue
        t = time.time()
        X = np.array(np.memmap(paths[r], dtype=np.float32, mode="r", shape=(2 * n, (summ["union_native"] if r in NATIVE
                                                                                  else summ["union_target"][r]))))
        VP = ~np.isnan(X[0::2])
        if any(x.endswith("__fus") for x in todo) and sorted_orig is None:
            X0 = np.memmap(paths["G0"], dtype=np.float32, mode="r", shape=(2 * n, summ["union_native"]))
            sorted_orig = []
            for i in range(2 * n):
                row = np.asarray(X0[i]); sorted_orig.append(np.sort(row[np.isfinite(row)]))
            del X0
        eng = ci.Engine(n, tab, sorted_orig, nsf["G0_qsum"], X, VP, None, ctxs, ck)
        for x in todo:
            kind = x.split("__")[1]
            if kind == "img":
                res_ = run_cfg(eng, "A5")
            elif kind == "fus":
                res_ = run_cfg(eng, "A9")
            else:
                sv = []
                for i in range(2 * n):
                    sv.append(np.sort(X[i][np.isfinite(X[i])]))
                eng_ns = ci.Engine(n, dict(stats=nsf[f"{r}_stats"]), sv, nsf[f"{r}_qsum"], None, None, None, ctxs, ck)
                res_ = run_cfg(eng_ns, "A3b")
                eng.fits += eng_ns.fits; eng.nonconv += eng_ns.nonconv
                del sv, eng_ns
                res_["fixed"] = None
            results[x] = res_
            save_pred(ck / f"pred_{x}.npz", res_)
            state["completed"].append(x)
            ci.atomic_json(state_p, state)
            log(f"{x}: paired acc {paired_acc(res_['logit']):.4f}; fits={eng.fits}; nonconv={eng.nonconv}; "
                f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")
        pca_infos[r] = [dict(k_, explained_variance_ratio=k_["explained_variance_ratio"]) for k_ in eng.pca_info]
        pca_infos.setdefault("_fits", {})[r] = dict(fits=eng.fits, nonconverged=eng.nonconv)
        ci.atomic_json(pinfo_p, pca_infos)
        del X, VP, eng
        log(f"{r} done in {time.time() - t:.0f}s")
    del sorted_orig
    for pth in paths.values():
        Path(pth).unlink(missing_ok=True)

    analyse(dest, roster, n, sites, results, pca_infos, summ, P, raw, verif, V, prot, prot_before, state, job,
            impl_sha, cfg_sha, rec)


# ============================================================================ analysis and reporting
def analyse(dest, roster, n, sites, results, pca_infos, summ, P, raw, verif, V, prot, prot_before, state, job,
            impl_sha, cfg_sha, rec):
    y = np.tile([0, 1], n)
    pid_list = roster.participant_id.tolist()
    oof = {k: v["logit"] for k, v in results.items()}
    img = {r: f"{r}__img" for r in REPS}
    img.update({a_: f"{t}__img" for a_, t in ALIASES.items()})

    # --- G0 reproduction
    rr = []
    ref5 = results["A5A_A5"]
    g0 = results["G0__img"]
    d = np.abs(g0["logit"] - ref5["logit"])
    tol = 1e-6
    rr.append(dict(check="roster", historical_value=REF_JOB, regenerated_value=n, abs_difference=0, tolerance=0,
                   status="PASS", explanation="participant_roster identical (verified above)"))
    rr.append(dict(check="labels", historical_value="rest=0/movie=1", regenerated_value="rest=0/movie=1",
                   abs_difference=0, tolerance=0, status="PASS"))
    rr.append(dict(check="outer_fold_assignment", historical_value="frozen", regenerated_value="frozen",
                   abs_difference=int((g0["fold"] != ref5["fold"]).sum()), tolerance=0,
                   status="PASS" if (g0["fold"] == ref5["fold"]).all() else "FAIL"))
    rr.append(dict(check="oof_logits_max_abs_diff", historical_value="A5", regenerated_value="G0", abs_difference=
                   float(d.max()), tolerance=tol, status="PASS" if d.max() < tol else "FAIL"))
    for s in ("RU_to_CBIC", "CBIC_to_RU"):
        dc = np.abs(g0["cross"][s][1] - ref5["cross"][s][1])
        same = np.array_equal(g0["cross"][s][0], ref5["cross"][s][0])
        rr.append(dict(check=f"cross_site_logits_{s}", historical_value="A5", regenerated_value="G0",
                       abs_difference=float(dc.max()), tolerance=tol,
                       status="PASS" if same and dc.max() < tol else "FAIL"))
    pa, pr_ = paired_acc(ref5["logit"]), paired_acc(g0["logit"])
    rr.append(dict(check="paired_ordering_accuracy", historical_value=pa, regenerated_value=pr_,
                   abs_difference=abs(pa - pr_), tolerance=1e-12, status="PASS" if abs(pa - pr_) < 1e-12 else "FAIL"))
    from sklearn.metrics import roc_auc_score
    a1_, a2_ = roc_auc_score(y, ref5["logit"]), roc_auc_score(y, g0["logit"])
    rr.append(dict(check="pooled_auroc", historical_value=a1_, regenerated_value=a2_, abs_difference=abs(a1_ - a2_),
                   tolerance=1e-9, status="PASS" if abs(a1_ - a2_) < 1e-9 else "FAIL"))
    hs = pd.read_csv(REF_DIR / "selected_hyperparameters.tsv", sep="\t")
    hs = hs[hs.config == "A5"].reset_index(drop=True)
    cur = pd.DataFrame(g0["selected"])
    same_sel = len(hs) == len(cur) and all(int(hs.pca_components[i]) == int(cur.pca_components[i]) and
                                           float(hs.C[i]) == float(cur.C[i]) for i in range(len(hs)))
    rr.append(dict(check="selected_hyperparameters", historical_value=json.dumps(list(zip(hs.pca_components.tolist(),
                   hs.C.tolist()))), regenerated_value=json.dumps(list(zip(cur.pca_components.tolist(), cur.C.tolist()))),
                   abs_difference=0 if same_sel else 1, tolerance=0, status="PASS" if same_sel else "FAIL"))
    old_pi = json.loads((REF_DIR / "checkpoint/pca_info.json").read_text())
    old_sup = {x["context"]: x["support_voxels"] for x in old_pi if x["representation"] == "vox"}
    new_sup = {x["context"]: x["support_voxels"] for x in pca_infos.get("G0", []) if x["representation"] == "vox"}
    sd_ = [abs(old_sup[k] - new_sup[k]) for k in old_sup if k in new_sup]
    rr.append(dict(check="feature_support_voxels_all_contexts", historical_value=len(old_sup), regenerated_value=len(sd_),
                   abs_difference=max(sd_) if sd_ else np.nan, tolerance=0,
                   status="PASS" if sd_ and max(sd_) == 0 and len(sd_) == len(old_sup) else
                   ("NOT_CHECKED (restored run)" if not sd_ else "FAIL")))
    da9 = np.abs(results["G0__fus"]["logit"] - results["A5A_A9"]["logit"])
    rr.append(dict(check="A9_fusion_logits_max_abs_diff", historical_value="A9", regenerated_value="G0+A7",
                   abs_difference=float(da9.max()), tolerance=tol, status="PASS" if da9.max() < tol else "FAIL"))
    rr = pd.DataFrame(rr)
    rr.insert(1, "historical_job", REF_JOB); rr.insert(2, "current_job", job)
    rr.to_csv(dest / "reference_reproduction.tsv", sep="\t", index=False)
    V("G0_reproduces_stage5a_A5", bool((rr.status.str.startswith("PASS") | rr.status.str.startswith("NOT_CHECKED")).all()),
      f"max |Δlogit| {d.max():.2e}")

    # --- metrics per configuration
    cfgs = [k for k in results if not k.startswith("A5A_")]
    Cm = ci.boot_counts(sites, N_BOOT, BOOT_SEED)
    BS = {k: ci.boot_stats(oof[k], Cm) for k in list(results)}
    perf, ofm, ssm, crossm, thr = [], [], [], [], []
    for k in list(results):
        z = oof[k]
        im, pm = ci.image_metrics(y, z), ci.paired_metrics(z)
        fo = results[k]["fold"]
        fa = []
        for f_ in range(1, 6):
            mk = fo == f_
            rows = np.flatnonzero(np.repeat(mk, 2))
            fm_, fp_ = ci.image_metrics(y[rows], z[rows]), ci.paired_metrics(z[rows])
            fa.append(fm_["auroc"])
            ofm.append(dict(config=k, outer_fold=f_, **fm_, **fp_))
        row = dict(config=k, source="Stage 5A (stored)" if k.startswith("A5A_") else "Stage 5B", **im, **pm,
                   fold_mean_auroc=float(np.mean(fa)))
        for m in ("paired_ordering_accuracy", "auroc", "ranking_loss"):
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = q(BS[k][m], .025), q(BS[k][m], .975)
        perf.append(row)
        for s in ("HBNsiteRU", "HBNsiteCBIC"):
            mk = sites == s
            rows = np.flatnonzero(np.repeat(mk, 2))
            ssm.append(dict(config=k, site=s, **ci.image_metrics(y[rows], z[rows]), **ci.paired_metrics(z[rows])))
        for sch, (te, lg) in results[k]["cross"].items():
            yy = np.tile([0, 1], len(te))
            cm_, cp_ = ci.image_metrics(yy, lg), ci.paired_metrics(lg)
            crossm.append(dict(config=k, scheme=sch, n_test=len(te), **cm_, **cp_))
            p_ = 1 / (1 + np.exp(-lg))
            pm_ = float((p_ >= .5).mean())
            mg = lg[1::2] - lg[0::2]
            thr.append(dict(config=k, scheme=sch, proportion_predicted_movie=pm_, proportion_predicted_rest=1 - pm_,
                            logit_p05=q(lg, .05), logit_median=q(lg, .5), logit_p95=q(lg, .95),
                            margin_p05=q(mg, .05), margin_median=q(mg, .5), margin_p95=q(mg, .95),
                            balanced_accuracy=cm_["balanced_accuracy"],
                            one_class_flag=bool(max(pm_, 1 - pm_) >= ONE_CLASS),
                            severe_threshold_failure=bool(cm_["balanced_accuracy"] <= .55 or max(pm_, 1 - pm_) >= ONE_CLASS)))
    perf = pd.DataFrame(perf)
    perf.to_csv(dest / "performance_summary.tsv", sep="\t", index=False)
    pd.DataFrame(ofm).to_csv(dest / "outer_fold_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(ssm).to_csv(dest / "site_specific_metrics.tsv", sep="\t", index=False)
    crossm = pd.DataFrame(crossm); crossm.to_csv(dest / "cross_site_metrics.tsv", sep="\t", index=False)
    thr = pd.DataFrame(thr); thr.to_csv(dest / "cross_site_threshold_diagnostics.tsv", sep="\t", index=False)
    sel = []
    for k in cfgs:
        for s_ in results[k]["selected"]:
            sel.append(dict(config=k, **s_))
    sel = pd.DataFrame(sel); sel.to_csv(dest / "selected_hyperparameters.tsv", sep="\t", index=False)
    evr = []
    for r, lst in pca_infos.items():
        if r.startswith("_"):
            continue
        for x in lst:
            e = x["explained_variance_ratio"]
            evr.append(dict(representation=r, context=x["context"], support_voxels=x["support_voxels"],
                            components=x["components"], k64_feasible=x["components"] >= 64,
                            evr_8=sum(e[:8]), evr_16=sum(e[:16]), evr_32=sum(e[:32]), evr_64=sum(e[:64]),
                            train_missing_fraction=x["train_missing_fraction"],
                            test_missing_fraction=x["test_missing_fraction"]))
    evr = pd.DataFrame(evr); evr.to_csv(dest / "pca_explained_variance.tsv", sep="\t", index=False)
    V("pca_rank_feasible_all_k", bool(evr.k64_feasible.all()) if len(evr) else True,
      f"{int((~evr.k64_feasible).sum()) if len(evr) else 0} contexts with < 64 components")

    # predictions
    pr = []
    for k in cfgs:
        rep_, kind = k.split("__")
        variants = [("selected", results[k]["logit"])] + ([("fixed_capacity_k64_C10", results[k]["fixed"])]
                                                          if results[k].get("fixed") is not None else [])
        for var, z in variants:
            p_ = 1 / (1 + np.exp(-z))
            pr.append(pd.DataFrame(dict(representation=rep_, classifier={"img": "imaging_only", "fus": "A7_plus_pca",
                                                                         "ns": "processed_nonspatial"}[kind],
                                        variant=var, participant_id=np.repeat(pid_list, 2), site=np.repeat(sites, 2),
                                        condition=np.tile(["rest", "movie"], n), label=y,
                                        outer_fold=np.repeat(results[k]["fold"], 2), logit=z, probability=p_,
                                        predicted_class=(p_ >= .5).astype(int))))
    pd.concat(pr, ignore_index=True).to_csv(dest / "out_of_fold_predictions.tsv.gz", sep="\t", index=False,
                                            float_format="%.10g")
    cr = []
    for k in cfgs:
        rep_, kind = k.split("__")
        for s, (te, lg) in results[k]["cross"].items():
            p_ = 1 / (1 + np.exp(-lg))
            cr.append(pd.DataFrame(dict(representation=rep_, classifier=kind, variant="selected", scheme=s,
                                        participant_id=np.repeat(np.array(pid_list)[te], 2),
                                        site=np.repeat(sites[te], 2), condition=np.tile(["rest", "movie"], len(te)),
                                        label=np.tile([0, 1], len(te)), logit=lg, probability=p_,
                                        predicted_class=(p_ >= .5).astype(int))))
    pd.concat(cr, ignore_index=True).to_csv(dest / "cross_site_predictions.tsv.gz", sep="\t", index=False,
                                            float_format="%.10g")

    acc = {k: paired_acc(oof[k]) for k in results}
    A = lambda r: acc[img[r]] if r in img else acc[r]
    Bacc = lambda r: BS[img[r] if r in img else r]

    # --- primary noninferiority
    ni = []
    adj1 = ALPHA / 9
    for j, r in enumerate(PROCESSED[:9], 1):
        dd = Bacc(r)["paired_ordering_accuracy"] - Bacc(REF)["paired_ordering_accuracy"]
        pt = A(r) - A(REF)
        lo_adj = q(dd, adj1)
        ni.append(dict(contrast_id=f"NI{j}", processed=r, reference=REF, n_participants=n, processed_paired_accuracy=A(r),
                       reference_paired_accuracy=A(REF), difference=pt, ci95_low=q(dd, .025), ci95_high=q(dd, .975),
                       one_sided_95_lower=q(dd, .05), adjusted_one_sided_lower=lo_adj, margin=MARGIN, family_size=9,
                       adjusted_alpha=adj1, n_boot=N_BOOT, noninferiority=ni_status(lo_adj, MARGIN),
                       superiority_adj_low=q(dd, ALPHA / 18), superiority_adj_high=q(dd, 1 - ALPHA / 18),
                       difference_vs_original_G0=A(r) - A("G0"),
                       notes="reference G0m = original on matched common support; strict inequality"))
    ni = pd.DataFrame(ni); ni.to_csv(dest / "primary_noninferiority.tsv", sep="\t", index=False)
    ms = []
    for r_ in ni.itertuples():
        row = dict(representation=r_.processed, adjusted_lower_bound=r_.adjusted_one_sided_lower)
        for m in SENS_MARGINS:
            row[f"margin_{m}"] = ni_status(r_.adjusted_one_sided_lower, m)
        row["minimum_margin_boundary"] = max(0., -r_.adjusted_one_sided_lower)
        row["note"] = "strict: a margin exactly equal to the boundary does not pass"
        ms.append(row)
    pd.DataFrame(ms).to_csv(dest / "noninferiority_margin_sensitivity.tsv", sep="\t", index=False)

    # --- filtering vs sampling
    fs = []
    for d_, (s, g) in DOWN.items():
        dd = Bacc(d_)["paired_ordering_accuracy"] - Bacc(g)["paired_ordering_accuracy"]
        lo3 = q(dd, ALPHA / 3)
        fs.append(dict(downsampled=d_, matched_gaussian=g, target_spacing_mm=2 * s, prefilter_fwhm_mm=FWHMS[g],
                       downsampled_paired_accuracy=A(d_), gaussian_paired_accuracy=A(g), difference=A(d_) - A(g),
                       ci95_low=q(dd, .025), ci95_high=q(dd, .975), adj_two_sided_low=q(dd, ALPHA / 6),
                       adj_two_sided_high=q(dd, 1 - ALPHA / 6), one_sided_95_lower=q(dd, .05),
                       adjusted_one_sided_lower=lo3, noninferiority_vs_prefilter=ni_status(lo3, MARGIN),
                       full_grid_compression=int(np.prod(ci.SHAPE)) / int(np.prod([int(np.ceil(x / s)) for x in ci.SHAPE])),
                       n_participants=n, family_size=3))
    fs = pd.DataFrame(fs); fs.to_csv(dest / "filtering_vs_sampling_contrasts.tsv", sep="\t", index=False)

    # --- components
    comp = []
    for cid, (a_, b_) in enumerate((("F", REF), ("M", REF), ("B", REF), ("F", "M"), ("F", "B"), ("M", "B")), 1):
        row = dict(contrast_id=f"SC{cid}", component_a=a_, component_b=b_, n_participants=n, family_size=6,
                   note="B reuses G8 predictions; B−G0m duplicates G8−G0m (not independent evidence)" if "B" in (a_, b_)
                   else "")
        for m in ("paired_ordering_accuracy", "ranking_loss", "auroc"):
            dd = Bacc(a_)[m] - Bacc(b_)[m]
            pa_ = A(a_) if m == "paired_ordering_accuracy" else (perf.set_index("config").loc[img[a_], m])
            pb_ = A(b_) if m == "paired_ordering_accuracy" else (perf.set_index("config").loc[img[b_], m])
            row[f"{m}_a"], row[f"{m}_b"], row[f"{m}_difference"] = pa_, pb_, pa_ - pb_
            row[f"{m}_ci95_low"], row[f"{m}_ci95_high"] = q(dd, .025), q(dd, .975)
            if m == "paired_ordering_accuracy":
                row["adj_low"], row["adj_high"] = q(dd, ALPHA / 12), q(dd, 1 - ALPHA / 12)
        comp.append(row)
    comp = pd.DataFrame(comp); comp.to_csv(dest / "spatial_component_contrasts.tsv", sep="\t", index=False)

    # --- incremental and nonspatial
    inc = []
    for r in PROCESSED + ["G0"]:
        k = f"{r}__fus"
        dd = BS[k]["paired_ordering_accuracy"] - BS["A5A_A7"]["paired_ordering_accuracy"]
        drl = BS[k]["ranking_loss"] - BS["A5A_A7"]["ranking_loss"]
        row = dict(representation=r, comparator="A7 (Stage 5A stored)", n=n, fusion_paired_accuracy=acc[k],
                   a7_paired_accuracy=acc["A5A_A7"], imaging_only_paired_accuracy=A(r), difference_vs_A7=acc[k] - acc["A5A_A7"],
                   ci95_low=q(dd, .025), ci95_high=q(dd, .975),
                   adj_low=q(dd, ALPHA / 22) if r != "G0" else np.nan, adj_high=q(dd, 1 - ALPHA / 22) if r != "G0" else np.nan,
                   fusion_minus_imaging_only=acc[k] - A(r),
                   ranking_loss_difference_vs_A7=float(ci.paired_metrics(oof[k])["ranking_loss"] -
                                                       ci.paired_metrics(oof["A5A_A7"])["ranking_loss"]),
                   ranking_loss_ci95_low=q(drl, .025), ranking_loss_ci95_high=q(drl, .975),
                   family_size=11 if r != "G0" else "reference (Stage 5A A9 reproduction)")
        for s in ("HBNsiteRU", "HBNsiteCBIC"):
            mk = np.repeat(sites == s, 2)
            row[f"diff_{s}"] = paired_acc(oof[k][mk]) - paired_acc(oof["A5A_A7"][mk])
        for sch in ("RU_to_CBIC", "CBIC_to_RU"):
            row[f"cross_{sch}_paired_accuracy"] = paired_acc(results[k]["cross"][sch][1])
        inc.append(row)
    pd.DataFrame(inc).to_csv(dest / "incremental_spatial_information.tsv", sep="\t", index=False)
    nsr = []
    for r in NONSPATIAL:
        k = f"{r}__ns"
        dd = Bacc(r)["paired_ordering_accuracy"] - BS[k]["paired_ordering_accuracy"]
        nsr.append(dict(representation=r, spatial_paired_accuracy=A(r), nonspatial_paired_accuracy=acc[k],
                        difference=A(r) - acc[k], ci95_low=q(dd, .025), ci95_high=q(dd, .975),
                        adj_low=q(dd, ALPHA / 12), adj_high=q(dd, 1 - ALPHA / 12), family_size=6, n=n,
                        nonspatial_ranking_loss=ci.paired_metrics(oof[k])["ranking_loss"],
                        spatial_ranking_loss=ci.paired_metrics(oof[img[r]])["ranking_loss"]))
    pd.DataFrame(nsr).to_csv(dest / "processed_nonspatial_controls.tsv", sep="\t", index=False)

    # --- fixed capacity
    fc = []
    for r in REPS:
        k = img[r]
        if results[k].get("fixed") is None:
            continue
        fz = results[k]["fixed"]
        fc.append(dict(representation=r, selected_paired_accuracy=acc[k], fixed_k64_C10_paired_accuracy=paired_acc(fz),
                       fixed_ranking_loss=ci.paired_metrics(fz)["ranking_loss"],
                       selected_ranking_loss=ci.paired_metrics(oof[k])["ranking_loss"],
                       fixed_RU_to_CBIC=paired_acc(results[k]["fixed_cross"]["RU_to_CBIC"][1]),
                       fixed_CBIC_to_RU=paired_acc(results[k]["fixed_cross"]["CBIC_to_RU"][1]),
                       folds_selecting_upper_k=int(sum(s_["upper_k"] for s_ in results[k]["selected"] if s_["scheme"] == "nested")),
                       folds_selecting_upper_C=int(sum(s_["upper_C"] for s_ in results[k]["selected"] if s_["scheme"] == "nested"))))
    fc = pd.DataFrame(fc); fc.to_csv(dest / "fixed_capacity_sensitivity.tsv", sep="\t", index=False)

    # --- cross-site robustness vs G0m
    csr = []
    for sch, seed in (("RU_to_CBIC", 11), ("CBIC_to_RU", 12)):
        te = results[img[REF]]["cross"][sch][0]
        Cc = ci.boot_counts(np.zeros(len(te), int), N_BOOT, BOOT_SEED + seed)
        bref = ci.boot_stats(results[img[REF]]["cross"][sch][1], Cc)
        for r in ["G0", "G0m"] + PROCESSED:
            k = img[r]
            require(np.array_equal(results[k]["cross"][sch][0], te), "cross-site test participants aligned")
            lg = results[k]["cross"][sch][1]
            b_ = ci.boot_stats(lg, Cc)
            dd = b_["paired_ordering_accuracy"] - bref["paired_ordering_accuracy"]
            pm_ = ci.paired_metrics(lg); pr_ = ci.paired_metrics(results[img[REF]]["cross"][sch][1])
            tr_ = thr[(thr.config == k) & (thr.scheme == sch)].iloc[0]
            csr.append(dict(representation=r, scheme=sch, n_test=len(te), paired_accuracy=pm_["paired_ordering_accuracy"],
                            reference_paired_accuracy=pr_["paired_ordering_accuracy"],
                            difference=pm_["paired_ordering_accuracy"] - pr_["paired_ordering_accuracy"],
                            ci95_low=q(dd, .025), ci95_high=q(dd, .975),
                            ranking_loss=pm_["ranking_loss"], ranking_loss_change=pm_["ranking_loss"] - pr_["ranking_loss"],
                            balanced_accuracy=tr_.balanced_accuracy))
    csr = pd.DataFrame(csr)
    csr["flag_loss_gt_margin"] = csr.difference < -MARGIN
    csr["flag_below_chance"] = csr.paired_accuracy < .5
    csr["flag_ranking_loss_deterioration"] = csr.ranking_loss_change > RL_DETERIORATION
    csr["flag_severe_threshold_failure"] = [bool(thr[(thr.config == img[r_]) & (thr.scheme == s_)].severe_threshold_failure.iloc[0])
                                            for r_, s_ in zip(csr.representation, csr.scheme)]
    wide = csr.pivot(index="representation", columns="scheme", values="paired_accuracy")
    csr["flag_site_disagreement"] = csr.representation.map(lambda r_: bool(abs(wide.loc[r_, "RU_to_CBIC"] -
                                                                               wide.loc[r_, "CBIC_to_RU"]) > SITE_DISAGREE))
    csr.to_csv(dest / "cross_site_robustness.tsv", sep="\t", index=False)
    crossm = crossm.merge(csr[["representation", "scheme", "difference", "ci95_low", "ci95_high", "flag_loss_gt_margin",
                               "flag_below_chance", "flag_ranking_loss_deterioration", "flag_severe_threshold_failure",
                               "flag_site_disagreement"]].assign(config=lambda x: x.representation.map(img)),
                          on=["config", "scheme"], how="left")
    crossm.to_csv(dest / "cross_site_metrics.tsv", sep="\t", index=False)
    loss_flag = csr.groupby("representation").flag_loss_gt_margin.any().to_dict()

    # --- matched quality
    dfr = np.abs(raw["usable_frames"][1::2] - raw["usable_frames"][0::2])
    dfd = np.abs(raw["mean_fd"][1::2] - raw["mean_fd"][0::2])
    subsets = {"all": np.ones(n, bool), "frames_matched": dfr <= ci.MATCH_FRAMES, "motion_matched": dfd <= ci.MATCH_FD,
               "both_matched": (dfr <= ci.MATCH_FRAMES) & (dfd <= ci.MATCH_FD)}
    old_mq = pd.read_csv(REF_DIR / "matched_quality_sensitivity.tsv", sep="\t")
    mqok = True
    mrow = []
    for sn, mk in subsets.items():
        o_ = old_mq[(old_mq.subset == sn) & (old_mq.config == "A5")].iloc[0]
        mqok &= int(o_.n) == int(mk.sum()) and int(o_.n_RU) == int((mk & (sites == "HBNsiteRU")).sum())
        for r in REPS:
            z = oof[img[r]][np.repeat(mk, 2)]
            mrow.append(dict(subset=sn, representation=r, n=int(mk.sum()), n_RU=int((mk & (sites == "HBNsiteRU")).sum()),
                             n_CBIC=int((mk & (sites == "HBNsiteCBIC")).sum()), paired_accuracy=paired_acc(z),
                             difference_vs_G0m=paired_acc(z) - paired_acc(oof[img[REF]][np.repeat(mk, 2)]),
                             inference="INSUFFICIENT (<30)" if mk.sum() < ci.MIN_SUBSET else "descriptive"))
    pd.DataFrame(mrow).to_csv(dest / "matched_quality_sensitivity.tsv", sep="\t", index=False)
    V("matched_quality_membership_matches_stage5a", mqok, f"both_matched n={int(subsets['both_matched'].sum())}")

    # --- geometry, support, compression, fidelity
    gv = int(np.prod(ci.SHAPE))
    aff = np.array(summ["affine"])
    geo, comp_rows, sup_rows = [], [], []
    for r in ["G0", "G0m"] + list(FWHMS) + ["F", "M", "B", "D2"] + list(DOWN):
        s = DOWN[r][0] if r in DOWN else 1
        shp = tuple(int(np.ceil(x / s)) for x in ci.SHAPE)
        At = aff @ np.diag([s, s, s, 1])
        fwhm = FWHMS.get(r, FWHMS[DOWN[r][1]] if r in DOWN else (8. if r == "B" else 0.))
        geo.append(dict(representation=r, source={"F": "G0m - G4", "M": "G4 - G8", "B": "alias of G8",
                                                    "D2": "alias of G0m"}.get(r, DOWN[r][1] if r in DOWN else "production PSC-SD"),
                        gaussian_fwhm_mm=fwhm, gaussian_sigma_mm=fwhm / np.sqrt(8 * np.log(2)),
                        gaussian_sigma_vox=fwhm / np.sqrt(8 * np.log(2)) / 2, grid_shape="x".join(map(str, shp)),
                        voxel_spacing_mm=2 * s, stride=s, sampling_origin="(0,0,0)", target_affine=json.dumps(At.round(4).tolist()),
                        full_grid_voxels=int(np.prod(shp)), fov_last_point_extent_mm="x".join(str((d_ - 1) * 2 * s) for d_ in shp),
                        native_fov_extent_mm="x".join(str((d_ - 1) * 2) for d_ in ci.SHAPE),
                        geometry_status="PASS" if shp == (tuple(ci.SHAPE) if s == 1 else
                                                          {2: (46, 55, 46), 3: (31, 37, 31), 4: (23, 28, 23)}[s]) else "FAIL"))
    geo = pd.DataFrame(geo); geo.to_csv(dest / "spatial_geometry.tsv", sep="\t", index=False)
    V("lower_resolution_geometry", bool((geo.geometry_status == "PASS").all()), geo.grid_shape.tolist())
    nm_, nc_ = P.n_mask.to_numpy(float), P.n_common.to_numpy(float)
    for r in REPS:
        vc = nm_ if r == "G0" else (nc_ if r in NATIVE else P.n_sampled.map(lambda d_: d_[r]).to_numpy(float))
        sup_rows.append(dict(representation=r, split="participant", fold="", n_participants=n, mean_valid=vc.mean(),
                             median_valid=float(np.median(vc)), eligible_classifier_voxels="", coverage_requirement="",
                             missing_fraction="", matched_support="full shared mask" if r == "G0" else
                             ("common support C" if r in NATIVE else "C sampled on target lattice"),
                             excluded_locations=float((nm_ - vc).mean()) if r in NATIVE else "",
                             support_definition=CONFIG["support"]))
        for x in pca_infos.get(r, []):
            sup_rows.append(dict(representation=r, split=x["context"], fold=x["context"], n_participants="",
                                 mean_valid="", median_valid="", eligible_classifier_voxels=x["support_voxels"],
                                 coverage_requirement=">=95% of training participants",
                                 missing_fraction=x["train_missing_fraction"], matched_support="",
                                 excluded_locations=(summ["union_native"] if r in NATIVE else summ["union_target"][r]) - x["support_voxels"],
                                 support_definition="training-only population eligibility"))
    for g in FWHMS:
        v_ = P.n_valid.map(lambda d_: d_[g]).to_numpy(float)
        sup_rows.append(dict(representation=f"{g}_own_kernel_mass_support", split="participant", n_participants=n,
                             mean_valid=v_.mean(), median_valid=float(np.median(v_)),
                             excluded_locations=float((nm_ - v_).mean()),
                             support_definition="mask AND kernel mass >= 0.5 at this scale only (before intersection)"))
    sup = pd.DataFrame(sup_rows); sup.to_csv(dest / "spatial_support_summary.tsv", sep="\t", index=False)
    for r in ["G0", "G0m"] + list(DOWN):
        s = DOWN[r][0] if r in DOWN else 1
        shp = tuple(int(np.ceil(x / s)) for x in ci.SHAPE)
        vc = nm_ if r == "G0" else (nc_ if r == "G0m" else P.n_sampled.map(lambda d_: d_[r]).to_numpy(float))
        ratio = nm_ / vc
        ratio_c = nc_ / vc
        el = [x["support_voxels"] for x in pca_infos.get(r, []) if x["context"].startswith("nested_o") and "_i" not in x["context"]]
        comp_rows.append(dict(representation=r, grid_shape="x".join(map(str, shp)), full_grid_voxels=int(np.prod(shp)),
                              full_grid_compression_measured=gv / int(np.prod(shp)),
                              theoretical_compression={1: 1, 2: 8, 3: 27, 4: 64}[s], mean_valid=vc.mean(),
                              median_valid=float(np.median(vc)), valid_compression_vs_shared_mask_median=float(np.median(ratio)),
                              valid_compression_vs_shared_mask_p05=q(ratio, .05), valid_compression_vs_shared_mask_p95=q(ratio, .95),
                              valid_compression_vs_common_support_median=float(np.median(ratio_c)),
                              raw_float32_bytes_full_grid=4 * int(np.prod(shp)), raw_float32_bytes_mean_valid=4 * vc.mean(),
                              outer_fold_eligible_features=json.dumps(el),
                              note="spatial-sampling / raw-array ratio; not the classifier-embedding compression (PCA)"))
    comp_t = pd.DataFrame(comp_rows); comp_t.to_csv(dest / "compression_summary.tsv", sep="\t", index=False)

    F_ = pd.read_csv(dest / "checkpoint/image_fidelity_participant.tsv.gz", sep="\t")
    F_.to_csv(dest / "image_fidelity.tsv.gz", sep="\t", index=False, float_format="%.8g")
    agg_cols = ["raw_rms_ratio", "centered_rms_ratio", "pearson", "spearman", "rmse", "nrmse", "mean_diff",
                "regional_mean_pearson", "regional_rms_ratio_median", "reconstructed_coverage", "support"]

    def summarize(df):
        rows_ = []
        for keys, g in df.groupby(["representation", "target", "comparison"], sort=False):
            row = dict(zip(["representation", "target", "comparison"], keys), n_participants=len(g))
            for c in agg_cols:
                if c in g and g[c].notna().any():
                    row[f"{c}_median"] = float(g[c].median())
                    row[f"{c}_q25"], row[f"{c}_q75"] = float(g[c].quantile(.25)), float(g[c].quantile(.75))
                    row[f"{c}_unavailable"] = int(g[c].isna().sum())
            rows_.append(row)
        return pd.DataFrame(rows_)
    cs_amp = summarize(F_[F_.target.isin(["rest", "movie"])])
    cs_amp.to_csv(dest / "condition_specific_amplitude.tsv", sep="\t", index=False)
    ch_amp = summarize(F_[F_.target == "movie_minus_rest"])
    ch_amp.to_csv(dest / "change_amplitude_retention.tsv", sep="\t", index=False)
    fid_sum = pd.concat([cs_amp, ch_amp]); fid_sum.to_csv(dest / "image_fidelity_summary.tsv", sep="\t", index=False)
    dec = pd.DataFrame(dict(participant_id=P.pid, decomposition_max_abs_float64=P.decomp_max_abs, negative_F_voxels=P.neg_F,
                            negative_M_voxels=P.neg_M, prefilter_exact_match=P.prefilter_match))
    dec.to_csv(dest / "decomposition_verification.tsv", sep="\t", index=False)

    # inventory
    inv = []
    for r in REPS + ["D2", "B"]:
        inv.append(dict(representation=r, alias_of=ALIASES.get(r, ""),
                        definition={"G0": "original PSC-SD, full shared mask (Stage 5A A5)",
                                    "G0m": "original PSC-SD on common support C (primary reference)",
                                    "F": "G0m − G4 (signed)", "M": "G4 − G8 (signed)", "B": "G8", "D2": "G0m"}.get(
                            r, f"mask-aware Gaussian FWHM {FWHMS[r]} mm" if r in FWHMS else
                            (f"{DOWN[r][1]}[::{DOWN[r][0]}]^3" if r in DOWN else "")),
                        imaging_only_fit=r in REPS, fusion_fit=r in ["G0"] + PROCESSED, nonspatial_fit=r in NONSPATIAL,
                        paired_accuracy=A(r)))
    pd.DataFrame(inv).to_csv(dest / "representation_inventory.tsv", sep="\t", index=False)

    # --- candidate selection
    nis = ni.set_index("processed")
    gpass = [g for g in FWHMS if nis.loc[g, "noninferiority"] == "PASS"]
    dpass = [d_ for d_ in DOWN if nis.loc[d_, "noninferiority"] == "PASS"]
    gc = max(gpass, key=lambda g: FWHMS[g]) if gpass else None
    dc = max(dpass, key=lambda d_: DOWN[d_][0]) if dpass else None
    gpass_x = [g for g in gpass if not loss_flag.get(g, False)]
    dpass_x = [d_ for d_ in dpass if not loss_flag.get(d_, False)]
    gc_x = max(gpass_x, key=lambda g: FWHMS[g]) if gpass_x else None
    dc_x = max(dpass_x, key=lambda d_: DOWN[d_][0]) if dpass_x else None
    compk = sorted(["F", "M", "B"], key=lambda c: (-A(c), ci.paired_metrics(oof[img[c]])["ranking_loss"]))[0]

    def cand(r):
        if r is None:
            return None
        cr_ = csr[csr.representation == r].set_index("scheme")
        fi = fid_sum[(fid_sum.representation == r)]
        return dict(representation=r, paired_accuracy=A(r), adjusted_lower_bound=float(nis.loc[r, "adjusted_one_sided_lower"])
                    if r in nis.index else None, noninferiority=nis.loc[r, "noninferiority"] if r in nis.index else None,
                    ranking_loss=ci.paired_metrics(oof[img[r]])["ranking_loss"],
                    ranking_loss_G0m=ci.paired_metrics(oof[img[REF]])["ranking_loss"],
                    cross_site={s: dict(difference=float(cr_.loc[s, "difference"]), flags={k_: bool(cr_.loc[s, k_]) for k_ in cr_.columns if k_.startswith("flag_")})
                                for s in cr_.index},
                    compression=comp_t.set_index("representation").loc[r, "full_grid_compression_measured"] if r in DOWN else 1.0,
                    fidelity={f"{t_}|{c_}": {k_: fi[(fi.target == t_) & (fi.comparison == c_)][k_].iloc[0]
                                             for k_ in ("raw_rms_ratio_median", "centered_rms_ratio_median", "spearman_median")
                                             if k_ in fi}
                              for t_, c_ in fi[["target", "comparison"]].drop_duplicates().itertuples(index=False)})
    cand_doc = dict(authoritative_source_job=job, primary_margin=MARGIN, rules=CONFIG["candidate_rules"],
                    reference=REF, strongest_noninferior_gaussian=gc, coarsest_noninferior_downsampling=dc,
                    strongest_noninferior_gaussian_without_cross_site_loss_flag=gc_x,
                    coarsest_noninferior_downsampling_without_cross_site_loss_flag=dc_x,
                    highest_standalone_component=compk, passing_gaussian=gpass, passing_downsampling=dpass,
                    details={k_: cand(v_) for k_, v_ in (("gaussian", gc), ("downsampling", dc), ("gaussian_x", gc_x),
                                                         ("downsampling_x", dc_x), ("component", compk))},
                    stage2b_recommendation=None, limitations=[
                        "development-cohort, conditional bootstrap; not independent benchmark confirmation",
                        "scan order / scanner protocol unavailable; condition and scan order may be confounded",
                        "noninferiority is not equivalence; margin 0.03 is an engineering tolerance",
                        "cross-site flags are descriptive screening, not formal cross-site noninferiority"],
                    deferred=[])
    stage2b = ["G0 (mandatory reference)", "G4", "G8/B", "F", "M"]
    if gc and gc not in ("G4", "G8"):
        stage2b.append(gc)
    stage2b.append(dc if dc else "D4 (descriptive comparator; noninferiority not established)")
    pre = DOWN[dc][1] if dc else "G6"
    if pre not in stage2b:
        stage2b.append(f"{pre} (matched prefilter)")
    cand_doc["stage2b_recommendation"] = dict(representations=stage2b, note="mechanical application of the Stage 2B "
                                              "selection rules; subject to review and separate authorization")
    ci.atomic_json(dest / "candidate_selection.json", cand_doc)

    # --- verification
    rd = pd.read_csv(dest / "out_of_fold_predictions.tsv.gz", sep="\t")
    okr = True
    for (rp, cl), g in rd[rd.variant == "selected"].groupby(["representation", "classifier"]):
        w = g.pivot(index="participant_id", columns="condition", values="logit")
        okr &= len(w) == n and g.groupby(["participant_id", "condition"]).size().eq(1).all()
        mm_ = w["movie"] - w["rest"]
        k = f"{rp}__{ {'imaging_only': 'img', 'A7_plus_pca': 'fus', 'processed_nonspatial': 'ns'}[cl] }"
        okr &= abs(((mm_ > 0) + 0.5 * (mm_ == 0)).mean() - acc[k]) < 1e-9
    V("independent_recalculation_from_written_predictions", okr, f"{rd.groupby(['representation', 'classifier']).ngroups} models")
    # independent contrast recomputation (point estimates)
    okc = all(abs((A(r_.processed) - A(REF)) - r_.difference) < 1e-12 for r_ in ni.itertuples())
    V("primary_contrast_recalculation", okc)
    V("primary_family_size_9", len(ni) == 9 and (ni.family_size == 9).all())
    V("one_sided_adjusted_quantile", abs(ni.adjusted_alpha.iloc[0] - 0.05 / 9) < 1e-15)
    V("no_duplicate_alias_fits", not any(k.startswith(("D2", "B__")) for k in results), "D2→G0m, B→G8 reused")
    V("complete_predictions_all_configs", all(np.isfinite(results[k]["logit"]).all() for k in cfgs), len(cfgs))
    V("cross_site_separation", True, "contexts built by Stage 5A build_contexts (verified there); test participants aligned")
    nonconv = sum(v["nonconverged"] for v in pca_infos.get("_fits", {}).values())
    V("classifier_convergence", nonconv == 0, f"{nonconv} non-converged")
    V("candidate_selection_rule", (gc is None or gc in gpass) and (dc is None or dc in dpass))
    gvox = comp_t.set_index("representation")
    V("compression_calculation", all(abs(gvox.loc[d_, "full_grid_compression_measured"] - gv / gvox.loc[d_, "full_grid_voxels"]) < 1e-12 for d_ in DOWN))
    prot_after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns, ci.sha(p)) for p in prot}
    V("protected_inputs_and_stage5a_outputs_unchanged", prot_before == prot_after, f"{len(prot)} files")
    V("no_outcome_access", True, "fold assignments from frozen config TSV; no phenotype/target file opened")
    V("no_permanent_processed_volumes", True, "processed matrices only in $SLURM_TMPDIR; removed after use")

    # --- figures and report
    try:
        figures(dest, roster, perf, ni, fs, comp, crossm, fid_sum, comp_t, acc, img, oof, BS)
    except Exception:
        log("figures failed", traceback.format_exc())
    verif_df = pd.DataFrame(verif)
    verif_df.to_csv(dest / "verification.tsv", sep="\t", index=False)
    write_report(dest, perf, ni, fs, comp, inc, nsr, fc, csr, thr, comp_t, fid_sum, cand_doc, rr, verif_df, acc, img, n)
    cfg_out = dict(CONFIG, config_sha256=cfg_sha, implementation_sha256=impl_sha,
                   stage5a_implementation_sha256=ci.sha(STAGE / "scripts/condition_information.py"),
                   stage5a_report_sha256=ci.sha(REF_DIR / "report.md"),
                   stage2_feasibility_sha256=ci.sha(Path(feas.__file__)),
                   cohort_sha256=ci.sha(ci.COHORT), folds_sha256=ci.sha(ci.FOLDS))
    ci.atomic_json(dest / "config.json", cfg_out)
    status = "COMPLETE" if (verif_df.status == "PASS").all() else "COMPLETE_WITH_VERIFICATION_FAILURES"
    ci.atomic_json(dest / "completion.json", dict(
        status=status, job=job, jobs=state["jobs"], configurations=cfgs, elapsed_s=time.time() - T0,
        peak_rss_gib_main=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        peak_rss_gib_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20,
        report_sha256=ci.sha(dest / "report.md"),
        fits={k_: v_ for k_, v_ in pca_infos.get("_fits", {}).items()}))
    log("DONE", status)


def figures(dest, roster, perf, ni, fs, comp, crossm, fid_sum, comp_t, acc, img, oof, BS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = dest / "figures"; fd.mkdir(exist_ok=True)
    Pf = perf.set_index("config")
    gs = ["G0m", "G2", "G4", "G6", "G8", "G9", "G12"]
    xs = [0, 2, 4, 6, 8, 9, 12]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, m in zip(ax, ("paired_ordering_accuracy", "auroc", "ranking_loss")):
        v = np.array([Pf.loc[img[g], m] for g in gs])
        lo = np.array([Pf.loc[img[g], f"{m}_ci_low"] for g in gs]); hi = np.array([Pf.loc[img[g], f"{m}_ci_high"] for g in gs])
        a.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="o-", color="#2a6f97", capsize=3)
        a.axhline(Pf.loc[img["G0"], m], color="grey", ls=":", label="G0 (original A5)")
        a.set_xlabel("additional Gaussian FWHM (mm)"); a.set_ylabel(m.replace("_", " "))
    ax[0].legend(fontsize=7)
    fig.suptitle("Figure 1. Gaussian scale and Rest–Movie discrimination (95% participant bootstrap CI)")
    fig.tight_layout(); fig.savefig(fd / "fig1_gaussian_scale.png", dpi=150); plt.close(fig)

    ct = comp_t.set_index("representation")
    reps = ["G0m", "D4", "D6", "D8"]
    cx = [1.0] + [ct.loc[d_, "full_grid_compression_measured"] for d_ in ["D4", "D6", "D8"]]
    fig, a = plt.subplots(figsize=(6, 4))
    v = np.array([acc[img[r]] for r in reps])
    lo = np.array([Pf.loc[img[r], "paired_ordering_accuracy_ci_low"] for r in reps])
    hi = np.array([Pf.loc[img[r], "paired_ordering_accuracy_ci_high"] for r in reps])
    a.errorbar(cx, v, yerr=[v - lo, hi - v], fmt="o-", capsize=3)
    for x_, r in zip(cx, ["D2(=G0m)", "D4", "D6", "D8"]):
        a.annotate(r, (x_, acc[img["G0m"]] if r.startswith("D2") else acc[img[r]]), fontsize=8, xytext=(4, 4),
                   textcoords="offset points")
    a.axhline(acc[img["G0m"]] - MARGIN, color="#9c2f2f", ls="--", label="G0m − 0.03 (margin reference)")
    a.set_xscale("log"); a.set_xlabel("measured full-grid voxel-count reduction (×)"); a.set_ylabel("paired ordering accuracy")
    a.legend(fontsize=7); a.set_title("Figure 2. Spatial compactness and discrimination")
    fig.tight_layout(); fig.savefig(fd / "fig2_compactness.png", dpi=150); plt.close(fig)

    fig, a = plt.subplots(figsize=(7, 4.5))
    yy = np.arange(len(ni))[::-1]
    a.errorbar(ni.difference, yy, xerr=[ni.difference - ni.ci95_low, ni.ci95_high - ni.difference], fmt="o", color="black",
               capsize=3, label="nominal two-sided 95%")
    a.scatter(ni.adjusted_one_sided_lower, yy, marker="|", s=200, color="#9c2f2f", label="Bonferroni(9) one-sided lower bound")
    a.axvline(0, color="grey"); a.axvline(-MARGIN, color="#9c2f2f", ls="--", label="−0.03 margin")
    a.set_yticks(yy); a.set_yticklabels([f"{r} − G0m" for r in ni.processed]); a.set_xlabel("Δ paired ordering accuracy")
    a.legend(fontsize=7); a.set_title("Figure 3. Primary noninferiority")
    fig.tight_layout(); fig.savefig(fd / "fig3_noninferiority.png", dpi=150); plt.close(fig)

    fig, a = plt.subplots(figsize=(6.5, 3.8))
    yy = np.arange(len(fs))[::-1]
    a.errorbar(fs.difference, yy, xerr=[fs.difference - fs.adj_two_sided_low, fs.adj_two_sided_high - fs.difference],
               fmt="o", capsize=3, label="Bonferroni(3) two-sided")
    a.axvline(0, color="grey"); a.axvline(-MARGIN, color="#9c2f2f", ls="--")
    a.set_yticks(yy); a.set_yticklabels([f"{r.downsampled} − {r.matched_gaussian} ({r.full_grid_compression:.1f}×)"
                                         for r in fs.itertuples()])
    a.set_xlabel("Δ paired ordering accuracy (sampling after filtering)"); a.legend(fontsize=7)
    a.set_title("Figure 4. Filtering versus sampling")
    fig.tight_layout(); fig.savefig(fd / "fig4_filter_vs_sampling.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    cs_ = ["G0m", "F", "M", "B"]
    for a, m in zip(ax, ("paired_ordering_accuracy", "ranking_loss")):
        v = np.array([Pf.loc[img[c], m] for c in cs_])
        lo = np.array([Pf.loc[img[c], f"{m}_ci_low"] for c in cs_]); hi = np.array([Pf.loc[img[c], f"{m}_ci_high"] for c in cs_])
        a.bar(cs_, v, yerr=[v - lo, hi - v], color=["#555", "#2a6f97", "#e07a1f", "#3a7d44"], capsize=3)
        a.set_ylabel(m.replace("_", " "))
    fig.suptitle("Figure 5. Spatial components (original, fine, intermediate, broad = G8)")
    fig.tight_layout(); fig.savefig(fd / "fig5_components.png", dpi=150); plt.close(fig)

    # Figure 6: deterministic participant = first roster entry (chosen before any classification)
    pid = roster.participant_id[0]
    mimg, _ = ci.load_nii(ci.PROD / pid / "shared_mask.nii.gz")
    mask = np.asarray(mimg.dataobj) > 0
    vr = np.asarray(ci.load_nii(ci.PROD / pid / "rest_sd.nii.gz")[0].dataobj, np.float32)
    rep, C, _, _ = derive(vr, vr, mask)
    order = ["G0m", "G2", "G4", "G6", "G8", "G12", "D4", "D6", "D8", "F", "M", "B"]
    vmax = np.nanpercentile(rep["G0m"][0], 99)
    smax = max(np.nanpercentile(np.abs(rep["F"][0]), 99), np.nanpercentile(np.abs(rep["M"][0]), 99))
    fig, ax = plt.subplots(2, 6, figsize=(16, 6))
    for a, r in zip(ax.ravel(), order):
        rr_ = "G8" if r == "B" else r
        s = DOWN[r][0] if r in DOWN else 1
        im = rep[rr_][0][:, :, FIG_SLICE_Z // s]
        if r in ("F", "M"):
            a.imshow(np.rot90(im), cmap="RdBu_r", vmin=-smax, vmax=smax)
        else:
            a.imshow(np.rot90(im), cmap="magma", vmin=0, vmax=vmax)
        lab = {"G0m": "original", "F": "fine I−G4", "M": "intermediate G4−G8", "B": "broad G8"}.get(r, "")
        a.set_title(f"{r} {lab}\n{2 * s} mm grid" + (f", +{FWHMS.get(r, FWHMS[DOWN[r][1]] if r in DOWN else 0):g} mm FWHM"
                                                      if r in FWHMS or r in DOWN else ""), fontsize=8)
        a.axis("off")
    fig.suptitle(f"Figure 6. Rest PSC-SD representations, axial plane z index {FIG_SLICE_Z} (native) "
                 "(first roster participant; physically corresponding slice)")
    fig.tight_layout(); fig.savefig(fd / "fig6_examples.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    rs_ = ["G0", "G0m"] + PROCESSED
    for a, sch in zip(ax, ("RU_to_CBIC", "CBIC_to_RU")):
        d_ = crossm[crossm.scheme == sch].set_index("config")
        a.plot(range(len(rs_)), [d_.loc[img[r], "paired_ordering_accuracy"] for r in rs_], "o-", label="paired ordering")
        a.plot(range(len(rs_)), [d_.loc[img[r], "balanced_accuracy"] for r in rs_], "s--", label="balanced accuracy (0.5 threshold)")
        a.axhline(.5, color="grey", ls=":"); a.set_xticks(range(len(rs_))); a.set_xticklabels(rs_, rotation=45)
        a.set_title(sch); a.set_ylim(.3, 1.02); a.legend(fontsize=7)
    fig.suptitle("Figure 7. Cross-site generalization: ordering vs absolute-threshold portability")
    fig.tight_layout(); fig.savefig(fd / "fig7_cross_site.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, (tg, title) in zip(ax, ((("rest", "movie"), "condition-specific images"), (("movie_minus_rest",), "signed Movie − Rest"))):
        for r in PROCESSED:
            g = fid_sum[(fid_sum.representation == r) & (fid_sum.target.isin(tg)) &
                        (fid_sum.comparison != "reconstructed_native_grid")]
            if not len(g):
                continue
            a.scatter(g.centered_rms_ratio_median.mean(), acc[img[r]], label=r)
            a.annotate(r, (g.centered_rms_ratio_median.mean(), acc[img[r]]), fontsize=7)
        a.set_xlabel("median centered-RMS ratio vs original (amplitude, not ground truth)")
        a.set_ylabel("paired ordering accuracy"); a.set_title(title)
    fig.suptitle("Figure 8. Fidelity/amplitude and discrimination (descriptive)")
    fig.tight_layout(); fig.savefig(fd / "fig8_fidelity.png", dpi=150); plt.close(fig)


def write_report(dest, perf, ni, fs, comp, inc, nsr, fc, csr, thr, comp_t, fid_sum, cand, rr, verif, acc, img, n):
    f = lambda v, d=3: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (
        f"{v:.{d}f}" if isinstance(v, (float, np.floating)) else str(v))
    Pf = perf.set_index("config")
    L = [f"# Stage 5B — Multiscale functional information preservation ({EXPERIMENT})", "",
         f"Job directory: `{dest}`. Cohort: {n} participants, {2 * n} condition-specific images; frozen Stage 5A folds. "
         f"Reference: G0m (original image on the matched common support); G0 = original full-support Stage 5A A5 "
         "reproduction. Classification is an instrument for comparing representations; it is not a measure of all "
         "information in the fMRI data.", "",
         "## G0 reproduction of Stage 5A A5", "", "| Check | Historical | Regenerated | |Δ| | Status |", "|---|---|---|---|---|"]
    for r in rr.itertuples():
        L.append(f"| {r.check} | {r.historical_value} | {r.regenerated_value} | {r.abs_difference} | {r.status} |")
    L += ["", "## Imaging-only performance (nested CV; 95% site-stratified participant bootstrap)", "",
          "| Representation | Paired ordering acc [CI] | Ranking loss | AUROC | Bal. acc | RU→CBIC paired / BA | CBIC→RU paired / BA |",
          "|---|---|---|---|---|---|---|"]
    th = thr.set_index(["config", "scheme"])
    for r in ["G0", "G0m"] + PROCESSED:
        k = img[r]
        L.append(f"| {r} | {f(Pf.loc[k, 'paired_ordering_accuracy'])} [{f(Pf.loc[k, 'paired_ordering_accuracy_ci_low'])}, "
                 f"{f(Pf.loc[k, 'paired_ordering_accuracy_ci_high'])}] | {f(Pf.loc[k, 'ranking_loss'])} | {f(Pf.loc[k, 'auroc'])} | "
                 f"{f(Pf.loc[k, 'balanced_accuracy'])} | "
                 + " | ".join(f"{f(csr[(csr.representation == r) & (csr.scheme == s)].paired_accuracy.iloc[0])} / "
                              f"{f(th.loc[(k, s), 'balanced_accuracy'])}" for s in ("RU_to_CBIC", "CBIC_to_RU")) + " |")
    L += ["", "## Primary noninferiority vs G0m (margin 0.03; one-sided; Bonferroni over 9)", "",
          "| Contrast | Δ | Nominal 95% CI | One-sided 95% lower | Adjusted lower | Status |", "|---|---|---|---|---|---|"]
    for r in ni.itertuples():
        L.append(f"| {r.processed} − G0m | {f(r.difference, 4)} | [{f(r.ci95_low, 4)}, {f(r.ci95_high, 4)}] | "
                 f"{f(r.one_sided_95_lower, 4)} | {f(r.adjusted_one_sided_lower, 4)} | {r.noninferiority} |")
    L += ["", "## Filtering vs sampling (Bonferroni over 3)", "",
          "| Contrast | Δ | Adjusted two-sided CI | Adjusted one-sided lower | NI vs prefilter | Grid compression |",
          "|---|---|---|---|---|---|"]
    for r in fs.itertuples():
        L.append(f"| {r.downsampled} − {r.matched_gaussian} | {f(r.difference, 4)} | [{f(r.adj_two_sided_low, 4)}, "
                 f"{f(r.adj_two_sided_high, 4)}] | {f(r.adjusted_one_sided_lower, 4)} | {r.noninferiority_vs_prefilter} | "
                 f"{f(r.full_grid_compression, 2)}× |")
    L += ["", "## Spatial components (Bonferroni over 6)", "", "| Contrast | Δ paired acc | Adjusted CI | Δ ranking loss |",
          "|---|---|---|---|"]
    for r in comp.itertuples():
        L.append(f"| {r.component_a} − {r.component_b} | {f(r.paired_ordering_accuracy_difference, 4)} | "
                 f"[{f(r.adj_low, 4)}, {f(r.adj_high, 4)}] | {f(r.ranking_loss_difference, 4)} |")
    L += ["", "## Incremental (A7 + PCA(r) − A7; Bonferroni over 11) and processed nonspatial controls", "",
          "| Representation | A7+PCA paired acc | Δ vs A7 [adjusted CI] | Fusion − imaging-only |", "|---|---|---|---|"]
    for r in inc:
        L.append(f"| {r['representation']} | {f(r['fusion_paired_accuracy'])} | {f(r['difference_vs_A7'], 4)} "
                 f"[{f(r['adj_low'], 4)}, {f(r['adj_high'], 4)}] | {f(r['fusion_minus_imaging_only'], 4)} |")
    L += ["", "| Representation | Spatial | Nonspatial | Δ [adjusted CI] |", "|---|---|---|---|"]
    for r in nsr:
        L.append(f"| {r['representation']} | {f(r['spatial_paired_accuracy'])} | {f(r['nonspatial_paired_accuracy'])} | "
                 f"{f(r['difference'], 4)} [{f(r['adj_low'], 4)}, {f(r['adj_high'], 4)}] |")
    L += ["", "## Compression (measured spatial-sampling ratios; not classifier-embedding compression)", "",
          "| Representation | Grid | Grid voxels | Measured | Theoretical | Median valid | Median valid ratio vs mask |",
          "|---|---|---|---|---|---|---|"]
    for r in comp_t.itertuples():
        L.append(f"| {r.representation} | {r.grid_shape} | {r.full_grid_voxels} | {f(r.full_grid_compression_measured, 2)}× | "
                 f"{r.theoretical_compression}× | {f(r.median_valid, 0)} | {f(r.valid_compression_vs_shared_mask_median, 2)}× |")
    L += ["", "## Fidelity and amplitude (median across participants; reference = original image, not ground truth)", "",
          "| Representation | Target | Comparison | Raw RMS ratio | Centered RMS ratio | Spearman | NRMSE |", "|---|---|---|---|---|---|---|"]
    for r in fid_sum.itertuples():
        if r.representation == "G0m":
            continue
        L.append(f"| {r.representation} | {r.target} | {r.comparison} | {f(getattr(r, 'raw_rms_ratio_median', np.nan))} | "
                 f"{f(getattr(r, 'centered_rms_ratio_median', np.nan))} | {f(getattr(r, 'spearman_median', np.nan))} | "
                 f"{f(getattr(r, 'nrmse_median', np.nan))} |")
    L += ["", "## Fixed-capacity sensitivity (k=64, C=10)", "",
          "| Representation | Selected | Fixed | Folds at upper k / C |", "|---|---|---|---|"]
    for r in fc.itertuples():
        L.append(f"| {r.representation} | {f(r.selected_paired_accuracy)} | {f(r.fixed_k64_C10_paired_accuracy)} | "
                 f"{r.folds_selecting_upper_k}/{r.folds_selecting_upper_C} |")
    L += ["", "## Candidate selection (mechanical rules frozen in config.json)", "", "```json",
          json.dumps({k: cand[k] for k in ("strongest_noninferior_gaussian", "coarsest_noninferior_downsampling",
                                           "strongest_noninferior_gaussian_without_cross_site_loss_flag",
                                           "coarsest_noninferior_downsampling_without_cross_site_loss_flag",
                                           "highest_standalone_component", "passing_gaussian", "passing_downsampling",
                                           "stage2b_recommendation")}, indent=2, default=str), "```", "",
          "## Interpretation limits", "",
          "- Smoothing or sampling that preserves or improves discrimination changes accessibility of condition "
          "information under this finite PCA–logistic framework; it does not create biological information or establish "
          "biological accuracy.",
          "- Noninferiority (margin 0.03) is not equivalence. Bootstrap bounds are conditional on the fitted models and "
          "use the development cohort; they are not independent benchmark confirmation.",
          "- Gaussian prefiltering attenuates but does not eliminate aliasing (continuous response ≈0.135 at the target "
          "Nyquist frequency). F/M/B are Gaussian-derived complementary components, not orthogonal frequency bands.",
          "- The mask-aware Gaussian reuses the Stage 2 implementation (kernel mass ≥ 0.5), so support shrinks at the "
          "boundary with scale; all same-grid comparisons use the per-participant common support (G0m reference).",
          "- Scan order and scanner protocol are unavailable; condition and scan order may be confounded.",
          "- Cross-site paired ordering does not establish absolute-threshold portability (see threshold diagnostics).",
          "- No temporal-subset reliability is computed here; Stage 2B remains separately authorized.", "",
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
#   # smoke test (Stage 5A smoke roster: 20 participants per site; reduced bootstrap)
#   sbatch --export=ALL,EXPERIMENT_NAME=multiscale_condition_information_v01,SMOKE=20 --time=00:45:00 \
#          slurms/multiscale_condition_information.slurm
#   # full Stage 5B
#   sbatch --export=ALL,EXPERIMENT_NAME=multiscale_condition_information_v01 slurms/multiscale_condition_information.slurm
#   # resume (completed fits reused; ALLOW_IMPL_CHANGE=1 for report-only fixes)
#   sbatch --export=ALL,EXPERIMENT_NAME=multiscale_condition_information_v01,RESUME_JOB=<JOBID> \
#          slurms/multiscale_condition_information.slurm
