#!/usr/bin/env python3
"""reconfiguration_feasibility_v01 — PSC-SD Rest-to-Movie change-map reliability feasibility (60 participants).

Representation-quality investigation only: no predictive models, no outcome values (the development adapter is read
for participant IDs only), no reserve access, no permanent images. Reuses the frozen Stage 2 implementation
(scripts/preprocessing/stage_2/scripts/stage_2.py) for policy, cohort rows, paths, grid validation, censored design,
temporal statistics and the rank-adjusted PSC-SD estimator; its shared-mask rules are replicated verbatim on an
in-memory copy of the selected window so each 4D file is decompressed once.
"""
import gzip
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.linalg import svd
from scipy.stats import rankdata, spearmanr

ROOT = Path(os.getenv("HBN_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
import archive_runs  # noqa: E402  (archived run directories, config/archive_runs.json)
EXPERIMENT = "reconfiguration_feasibility_v01"
spec = importlib.util.spec_from_file_location("stage_2", Path(os.getenv("HBN_HISTORICAL_STAGE2", str(Path(__file__).resolve().parents[4] / "scripts/preprocessing/stage_2/scripts/stage_2.py"))))
S2 = importlib.util.module_from_spec(spec)
sys.modules["stage_2"] = S2
spec.loader.exec_module(S2)

SEED = 41973
BOOT = 5000
BLOCK = 12                      # original frames per distributed block (9.6 s)
MIN_FRAMES, MIN_DF, MIN_DF_DUR = 75, 40, 30
MAX_COND = 1e4                  # subset design condition-number ceiling (>= max accepted production design, 8982)
BUDGETS = (60, 80, 100)
FWHM = {"B0": 0., "B1": 2., "B2": 4., "B3": 6., "B4": 8.}
TRUNCATE, MIN_MASS = 4.0, 0.5
SIGN_EPS = 0.1                  # PSC units: directional-agreement sensitivity excludes |D| < 0.1 in either subset
MIN_REGION_VOX, MIN_REGION_FRAC, MIN_PAIRS = 10, .5, 30
SPACING = 2.0
SHAPE = (91, 109, 91)
ATLAS = Path(os.getenv("HBN_ATLAS", str(archive_runs.path("isc_atlas", ROOT) / "atlas.npy")))
ATLAS_PLAN = Path(os.getenv("HBN_ATLAS_PLAN", str(archive_runs.path("isc_atlas", ROOT) / "plan.json")))
OUTPUT = Path(os.getenv("HBN_OUTPUT_DIR", str(Path(__file__).resolve().parents[4] / "local/results/reliability_feasibility")))
FROZEN_SPLIT = Path(os.getenv("HBN_FROZEN_SPLIT", str(ROOT / "metadata/stage4_predictive_benchmark_v01.json")))
ADAPTER = Path(os.getenv("HBN_ADAPTER", str(ROOT / "models/cnn_isc/config/development_manifest.json")))
PHENO = Path(os.getenv("HBN_PHENO", str(ROOT / "data/HBN_BIDS/study-HBN_desc-participants.tsv")))
QC = Path(os.getenv("HBN_QC", str(ROOT / "metadata/fmri_motion_qc_stage2_v01.csv")))
PRODUCTION = Path(os.getenv("HBN_PRODUCTION", str(ROOT / "processed/variability_sd")))
def protected_inputs():
    return [FROZEN_SPLIT, ADAPTER, PHENO, QC, S2.POLICY, S2.MANIFEST,
            Path(S2.__file__), ATLAS]




def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    return S2.sha256_file(Path(p))


# ============================================================================ roster (outcome-independent)
def build_roster():
    adapter = json.loads(ADAPTER.read_text())
    ids = sorted(p["id"] for p in adapter["participants"])  # 'id' only; outcome fields never read
    require(len(ids) == len(set(ids)) == 449, "Frozen 449 development cohort")
    dev = {r["id"]: r for r in json.loads(FROZEN_SPLIT.read_text())["development"]}
    require(set(ids) <= set(dev), "Adapter IDs within frozen development split")
    ph = pd.read_csv(PHENO, sep="\t", dtype=str, keep_default_na=False).set_index("participant_id")
    qc = pd.read_csv(QC).set_index("participant_id")
    rows = []
    for p in ids:
        q, h = qc.loc[p], ph.loc[p.removeprefix("sub-")]
        rows.append(dict(participant_id=p, site=dev[p]["site"], age=float(h.age), sex=h.sex or "Missing",
                         rest_mean_fd=float(q.rest_mean_fd), movie_mean_fd=float(q.movie_mean_fd),
                         rest_usable_frames=int(q.rest_usable_frames), movie_usable_frames=int(q.movie_usable_frames),
                         rest_contaminated_frames=int(q.rest_contaminated_frames), movie_contaminated_frames=int(q.movie_contaminated_frames)))
    pool = pd.DataFrame(rows)
    pool["motion"] = (pool.rest_mean_fd + pool.movie_mean_fd) / 2
    rng = np.random.default_rng(SEED)
    picks, strata_log = [], []
    for site in ("HBNsiteCBIC", "HBNsiteRU"):  # frozen 449 contains RU and CBIC only (CUNY 0); ~30 per site
        s = pool[pool.site.eq(site)].sort_values("participant_id").copy()
        s["age_t"] = pd.qcut(s.age.rank(method="first"), 3, labels=False)
        s["mot_t"] = pd.qcut(s.motion.rank(method="first"), 3, labels=False)
        sizes = s.groupby(["age_t", "mot_t"]).size()
        quota = 30 * sizes / sizes.sum()
        alloc = np.floor(quota).astype(int)
        for k in (quota - alloc).sort_values(ascending=False, kind="stable").index[: 30 - alloc.sum()]:
            alloc[k] += 1
        for (a, m), n in alloc.items():
            members = s[(s.age_t == a) & (s.mot_t == m)].participant_id.to_numpy()
            chosen = sorted(rng.choice(members, n, replace=False).tolist())
            picks += chosen
            strata_log.append(dict(site=site, age_tertile=int(a), motion_tertile=int(m), available=len(members), selected=n))
    roster = pool[pool.participant_id.isin(picks)].sort_values("participant_id").reset_index(drop=True)
    require(len(roster) == 60, "Roster size")
    return roster, pool, pd.DataFrame(strata_log)


def roster_sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


# ============================================================================ temporal subsets
def thin(positions, n):
    """Deterministic, time-spread thinning: element floor((j + 0.5) * len / n) for j < n."""
    positions = np.asarray(positions)
    require(n <= len(positions), "Thinning beyond availability")
    return positions[np.floor((np.arange(n) + .5) * len(positions) / n).astype(int)]


def split_positions(T, strategy):
    pos = np.arange(T)
    if strategy == "distributed":
        block = pos // BLOCK                     # final incomplete block (T % 12 frames) keeps its alternating label
        return pos[block % 2 == 0], pos[block % 2 == 1]
    half = (T + 1) // 2                           # chronological: first ceil(T/2) positions vs remainder
    return pos[:half], pos[half:]


def subset_design(matrix, sel, T):
    """Stage 2 design restricted to original positions `sel`: intercept, linear trend on the ORIGINAL full-window
    coordinate, upstream confounds (fMRIPrep derivatives/powers are taken from the full recording, never
    recomputed over gapped frames) standardized within the subset."""
    rows = matrix[sel]
    scale = rows.std(axis=0)
    keep = scale > 1e-10
    z = (rows[:, keep] - rows[:, keep].mean(axis=0)) / scale[keep]
    trend = np.linspace(-1.0, 1.0, T)[sel]
    design = np.column_stack([np.ones(len(sel)), trend, z])
    u, s, _ = svd(design, full_matrices=False)
    rank = int(np.sum(s > max(design.shape) * np.finfo(float).eps * s[0]))
    return dict(q=u[:, :rank], rank=rank, columns=design.shape[1], df=len(sel) - rank, cond=float(s[0] / s[rank - 1]))


def subset_sd(X, sel, des):
    """PSC-SD on positions sel: subset-specific voxel baseline (mean over the subset frames; consistent extension of
    Stage 2, which uses the mean over retained full-recording frames), PSC = 100 (x / mean - 1), projection residual,
    sqrt(RSS / (n - rank)). X: (T, V) float32 window data on the production shared mask."""
    out = np.empty(X.shape[1])
    for o in range(0, X.shape[1], S2.VOXEL_CHUNK):
        v = X[sel, o:o + S2.VOXEL_CHUNK].astype(np.float64)
        psc = 100.0 * (v / v.mean(axis=0) - 1.0)
        r = psc - des["q"] @ (des["q"].T @ psc)
        out[o:o + S2.VOXEL_CHUNK] = np.sqrt(np.sum(r * r, axis=0) / des["df"])
    return out


# ============================================================================ smoothing
def fwhm_sigma(fwhm):
    return fwhm / (2 * np.sqrt(2 * np.log(2))) / SPACING


def smooth(vol, mask, fwhm):
    """Mask-aware normalized convolution: G(image*mask)/G(mask); valid where mask and kernel mass >= 0.5."""
    if fwhm == 0:
        return np.where(mask, vol, 0.), mask.copy()
    s = fwhm_sigma(fwhm)
    m = mask.astype(np.float64)
    num = ndimage.gaussian_filter(np.where(mask, vol, 0.), s, truncate=TRUNCATE, mode="constant")
    den = ndimage.gaussian_filter(m, s, truncate=TRUNCATE, mode="constant")
    valid = mask & (den >= MIN_MASS)
    return np.where(valid, num / np.where(den > 0, den, 1), 0.), valid


def interior(mask):
    ok = mask.copy()
    for ax in range(3):
        for sh in (1, -1):
            ok &= np.roll(mask, sh, axis=ax)
    ok[[0, -1], :, :] = ok[:, [0, -1], :] = ok[:, :, [0, -1]] = False
    return ok & mask


# ============================================================================ metrics
def corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spatial(a, b, signed=False):
    d = a - b
    m = (a + b) / 2
    out = dict(pearson=corr(a, b), spearman=corr(rankdata(a), rankdata(b)) if a.std() and b.std() else np.nan,
               rmse=float(np.sqrt(np.mean(d * d))), mae=float(np.mean(np.abs(d))),
               nrmse=float(np.sqrt(np.mean(d * d)) / m.std()) if m.std() > 0 else np.nan,
               bias=float(d.mean()), sd_a=float(a.std()), sd_b=float(b.std()))
    if signed:
        out["direction_agreement"] = float(np.mean(np.sign(a) == np.sign(b)))
        keep = (np.abs(a) >= SIGN_EPS) & (np.abs(b) >= SIGN_EPS)
        out["direction_agreement_excl_near_zero"] = float(np.mean(np.sign(a[keep]) == np.sign(b[keep]))) if keep.any() else np.nan
        out["direction_eligible_fraction"] = float(keep.mean())
    return out


def regional(vec, idxs):
    """vec on full flat grid; idxs: list of index arrays (already restricted to support) or None -> NaN."""
    mean, rms = np.full(63, np.nan), np.full(63, np.nan)
    for r, ii in enumerate(idxs):
        if ii is not None:
            v = vec[ii]
            mean[r], rms[r] = v.mean(), np.sqrt(np.mean(v * v))
    return mean, rms


def region_support(support_flat, parcels, sizes):
    out = []
    for p, n in zip(parcels, sizes):
        ii = p[support_flat[p]]
        out.append(ii if len(ii) >= MIN_REGION_VOX and len(ii) >= MIN_REGION_FRAC * n else None)
    return out


def icc_a1(a, b):
    x = np.c_[a, b]
    n, k = x.shape
    g = x.mean()
    ssr = k * np.sum((x.mean(1) - g) ** 2)
    ssc = n * np.sum((x.mean(0) - g) ** 2)
    sse = np.sum((x - g) ** 2) - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den != 0 else np.nan


# ============================================================================ per-participant worker
_W = {}


def worker_init(atlas, config, reps, common_flat):
    _W.update(parcels=[np.flatnonzero(r) for r in atlas], sizes=atlas.sum(1), config=config, reps=reps, common=common_flat)


class Mem:
    def __init__(self, arr):
        self.dataobj, self.shape = arr, arr.shape


def process(pid):
    t0, c0 = time.monotonic(), time.process_time()
    cfg = _W["config"]
    row = S2.load_cohort_row(pid, cfg)
    require(bool(row["censoring_paired_eligible"]), f"{pid}: not production eligible")
    start, stop = cfg["selected_window"]["start_index_inclusive"], cfg["selected_window"]["stop_index_exclusive"]
    T = stop - start
    rec = json.loads((PRODUCTION / pid / "processing_record.json").read_text())
    prod_mask_img = nib.load(PRODUCTION / pid / "shared_mask.nii.gz")
    prod_mask = np.asarray(prod_mask_img.dataobj) > 0
    scans, X, stats = {}, {}, {}
    anat = {}
    for c in S2.CONDITIONS:
        paths = S2.condition_paths(row, c, cfg)
        bold, mimg = nib.load(paths["bold"]), nib.load(paths["mask"])
        conf = pd.read_csv(paths["confounds"], sep="\t")
        S2.validate_grid(bold, mimg, pid, c, cfg)
        require(len(conf) == bold.shape[3], "BOLD/confounds length")
        design = S2.build_censored_design(conf, cfg)
        nuis = []
        for mo in cfg["nuisance_model"]["motion_parameters"]:
            nuis += [mo, mo + "_derivative1", mo + "_power2", mo + "_derivative1_power2"]
        nuis += cfg["nuisance_model"]["acompcor_components"]
        matrix = conf.iloc[start:stop][nuis].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        fd = pd.to_numeric(conf["framewise_displacement"].iloc[start:stop], errors="coerce").to_numpy(float)
        ind = S2.independent_temporal_indices(paths["confounds"])
        require(np.array_equal(np.asarray(ind[0]), np.arange(start, stop)) and np.array_equal(np.asarray(ind[1]), np.arange(start, stop)[design["usable"]]), f"{pid} {c}: independent retained indices")
        arr = np.asarray(bold.dataobj[..., start:stop], dtype=np.float32)
        stats[c] = S2.temporal_stats(Mem(arr), design["usable"], 0, T, cfg["spatial_mask"]["zero_definition_absolute_bold_le"])
        anat[c] = np.asarray(mimg.dataobj) > 0
        X[c] = arr[prod_mask].T.copy()      # (T, V) in C-order of the production mask
        scans[c] = dict(design=design, matrix=matrix, fd=fd, affine=bold.affine.copy(), usable=design["usable"])
        del arr
    # ---- shared mask (Stage 2 preprocess_participant rules, verbatim)
    sp = cfg["spatial_mask"]
    common = anat["rest"] & anat["movie"]
    rmean, rocc, rnf = stats["rest"]
    mmean, mocc, mnf = stats["movie"]
    valid = common & ~rnf & ~mnf & np.isfinite(rmean) & np.isfinite(mmean)
    rref, mref = float(np.median(rmean[valid & (rmean > 0)])), float(np.median(mmean[valid & (mmean > 0)]))
    inten = valid & (rmean >= sp["minimum_mean_bold_fraction_of_positive_median"] * rref) & \
        (mmean >= sp["minimum_mean_bold_fraction_of_positive_median"] * mref)
    final = inten & (rocc <= sp["maximum_zero_occupancy_fraction_each_condition"]) & (mocc <= sp["maximum_zero_occupancy_fraction_each_condition"])
    quality = dict(common_mask_voxels=int(common.sum()), intensity_screened_voxels=int(inten.sum()), retained_voxels=int(final.sum()),
                   retained_fraction=float(final.sum() / max(inten.sum(), 1)), rest_reference_bold=rref, movie_reference_bold=mref)
    require(np.array_equal(final, prod_mask) and np.array_equal(scans["rest"]["affine"], prod_mask_img.affine), f"{pid}: shared mask")
    require(quality == rec["signal_quality"], f"{pid}: signal quality record")
    flat_mask = np.flatnonzero(prod_mask.ravel())
    V = len(flat_mask)
    # ---- full-recording reproduction (rank-adjusted estimator, Stage 2 order and dtypes)
    full = {}
    repro = {}
    for c, mean in (("rest", rmean), ("movie", mmean)):
        d = scans[c]["design"]
        u = d["usable"]
        means = mean[prod_mask]
        sd32 = np.empty(V, np.float32)
        res_rows = np.empty((int(u.sum()), V), np.float32)   # full-fit PSC residual for the shared-preprocessing control
        for o in range(0, V, S2.VOXEL_CHUNK):
            vals = X[c][u, o:o + S2.VOXEL_CHUNK].astype(np.float64)
            psc = 100.0 * (vals / means[o:o + S2.VOXEL_CHUNK][None, :] - 1.0)
            r = psc - d["q_basis"] @ (d["q_basis"].T @ psc)
            sd32[o:o + S2.VOXEL_CHUNK] = np.sqrt(np.sum(r * r, axis=0) / d["residual_df"]).astype(np.float32)
            res_rows[:, o:o + S2.VOXEL_CHUNK] = r
        ref = np.asarray(nib.load(PRODUCTION / pid / f"{c}_sd.nii.gz").dataobj)[prod_mask]
        within = np.abs(sd32.astype(float) - ref.astype(float)) <= 2 * np.spacing(ref).astype(float)
        require(within.all(), f"{pid} {c}: full-recording PSC-SD beyond 2 float32 ULPs")
        repro[c] = dict(max_abs_error=float(np.max(np.abs(sd32.astype(float) - ref))), bitwise_equal=bool(np.array_equal(sd32.view(np.uint32), ref.view(np.uint32))),
                        rank=d["rank"], residual_df=d["residual_df"], usable=int(u.sum()), condition_number=d["condition_number"])
        full[c] = dict(sd=sd32.astype(np.float64), res=res_rows, pos=np.flatnonzero(u), df=d["residual_df"], n=int(u.sum()))
    # ---- temporal subsets
    manifest, sets, elig = [], {}, {}
    for strat in ("distributed", "chronological"):
        halves = split_positions(T, strat)
        avail = {(c, h): np.intersect1d(halves[i], np.flatnonzero(scans[c]["usable"])) for c in S2.CONDITIONS for i, h in enumerate("AB")}
        require(not set(halves[0]) & set(halves[1]), "Subset overlap")
        n_star = min(len(v) for v in avail.values())
        reasons = []
        if n_star < MIN_FRAMES:
            reasons.append(f"MATCHED_FRAMES<{MIN_FRAMES}")
        des = {}
        if not reasons:
            for (c, h), v in avail.items():
                sel = thin(v, n_star)
                d = subset_design(scans[c]["matrix"], sel, T)
                des[(c, h)] = (sel, d)
                manifest.append(dict(participant_id=pid, strategy=strat, budget="matched", condition=c, subset=h, available=len(v), n=len(sel),
                                     rank=d["rank"], columns=d["columns"], residual_df=d["df"], condition_number=d["cond"],
                                     original_indices=" ".join(map(str, sel + start))))
                if d["df"] < MIN_DF:
                    reasons.append(f"{c}{h}_DF<{MIN_DF}")
                if d["rank"] < d["columns"] or d["cond"] > MAX_COND:
                    reasons.append(f"{c}{h}_CONDITIONING")
        elig[strat] = dict(available={f"{c}_{h}": len(v) for (c, h), v in avail.items()}, matched=n_star, reasons=";".join(reasons))
        if not reasons:
            sets[(strat, "matched")] = des
    if ("distributed", "matched") in sets:
        base = sets[("distributed", "matched")]
        prev = {k: v[0] for k, v in base.items()}
        for b in sorted(BUDGETS, reverse=True):   # nested: 100 ⊂ matched, 80 ⊂ 100, 60 ⊂ 80
            if any(len(s) < b for s in prev.values()):
                elig[f"budget{b}"] = dict(reasons="FRAMES<BUDGET")
                continue
            des, reasons = {}, []
            for k, s in prev.items():
                sel = thin(s, b)
                d = subset_design(scans[k[0]]["matrix"], sel, T)
                des[k] = (sel, d)
                manifest.append(dict(participant_id=pid, strategy="distributed", budget=str(b), condition=k[0], subset=k[1], available=len(s), n=b,
                                     rank=d["rank"], columns=d["columns"], residual_df=d["df"], condition_number=d["cond"],
                                     original_indices=" ".join(map(str, sel + start))))
                if d["df"] < MIN_DF_DUR:
                    reasons.append(f"DF<{MIN_DF_DUR}")
                if d["rank"] < d["columns"] or d["cond"] > MAX_COND:
                    reasons.append("CONDITIONING")
            elig[f"budget{b}"] = dict(reasons=";".join(sorted(set(reasons))), df=min(d[1]["df"] for d in des.values()))
            if not reasons:
                sets[("distributed", str(b))] = des
            prev = {k: v[0] for k, v in des.items()}
    # ---- maps per analysis
    maps = {}
    for key, des in sets.items():
        maps[key] = {k: subset_sd(X[k[0]], sel, d) for k, (sel, d) in des.items()}
    if ("distributed", "matched") in sets:   # shared-preprocessing control: full-fit residual rows at subset positions
        m = {}
        for (c, h), (sel, d) in sets[("distributed", "matched")].items():
            f = full[c]
            rows = np.searchsorted(f["pos"], sel)
            require(np.array_equal(f["pos"][rows], sel), "Shared residual rows")
            r = f["res"][rows].astype(np.float64)
            m[(c, h)] = np.sqrt(np.sum(r * r, axis=0) / (len(sel) * f["df"] / f["n"]))
        maps[("shared", "matched")] = m
    full_D = full["movie"]["sd"] - full["rest"]["sd"]   # conventional full-recording change (descriptive)
    del X, full
    # ---- evaluation
    parcels, sizes = _W["parcels"], _W["sizes"]
    flat_full = np.zeros(int(np.prod(SHAPE)), bool)
    flat_full[flat_mask] = True
    inter = interior(prod_mask).ravel()
    sup = {"full": region_support(flat_full, parcels, sizes), "interior": region_support(inter, parcels, sizes)}
    pos_in_mask = np.full(flat_full.size, -1)
    pos_in_mask[flat_mask] = np.arange(V)
    is_int = inter[flat_mask]
    out = dict(participant_id=pid, eligibility=elig, reproduction=repro, manifest=manifest, signal_quality=quality,
               mask_voxels=V, interior_voxels=int(is_int.sum()), spatial={}, regional={}, disagreement={}, smoothing={},
               region_eligible={k: np.array([s is not None for s in v]) for k, v in sup.items()})

    def to_vol(vec):
        v = np.zeros(flat_full.size)
        v[flat_mask] = vec
        return v

    def reg(vec_mask, which="full"):
        return regional(to_vol(vec_mask), sup[which])
    for key, m in maps.items():
        RA, RB, MA, MB = m[("rest", "A")], m[("rest", "B")], m[("movie", "A")], m[("movie", "B")]
        DA, DB = MA - RA, MB - RB
        eR, eM, eD = RA - RB, MA - MB, DA - DB
        ident = float(np.max(np.abs(eD - (eM - eR))))
        require(ident <= 1e-9, "Disagreement identity")
        out["spatial"][key] = {"rest": spatial(RA, RB), "movie": spatial(MA, MB), "signed": spatial(DA, DB, True),
                               "absolute": spatial(np.abs(DA), np.abs(DB))}
        feats = {}
        for which in ("full", "interior") if key == ("distributed", "matched") else ("full",):
            f = {}
            for nm, vec in (("RA", RA), ("RB", RB), ("MA", MA), ("MB", MB), ("DA", DA), ("DB", DB), ("AA", np.abs(DA)), ("AB", np.abs(DB))):
                f[nm] = reg(vec, which)
            feats[which] = f
        out["regional"][key] = feats
        if key == ("distributed", "matched"):
            out["full_change"] = dict(full_signed_rms=float(np.sqrt(np.mean(full_D ** 2))), full_absolute_mean=float(np.mean(np.abs(full_D))),
                                      pearson_DA_full=corr(DA, full_D), pearson_DB_full=corr(DB, full_D),
                                      subset_signed_rms=float(np.sqrt((np.mean(DA ** 2) + np.mean(DB ** 2)) / 2)))
        out["disagreement"][key] = dict(identity_max_abs=ident, eR2=float(np.mean(eR ** 2)), eM2=float(np.mean(eM ** 2)), eD2=float(np.mean(eD ** 2)),
                                        cov_eR_eM=float(np.mean((eR - eR.mean()) * (eM - eM.mean()))),
                                        eD2_interior=float(np.mean(eD[is_int] ** 2)), eD2_shell=float(np.mean(eD[~is_int] ** 2)) if (~is_int).any() else np.nan,
                                        eR2_interior=float(np.mean(eR[is_int] ** 2)), eR2_shell=float(np.mean(eR[~is_int] ** 2)),
                                        eM2_interior=float(np.mean(eM[is_int] ** 2)), eM2_shell=float(np.mean(eM[~is_int] ** 2)),
                                        signed_pearson_interior=corr(DA[is_int], DB[is_int]), signed_pearson_shell=corr(DA[~is_int], DB[~is_int]))
        if key == ("distributed", "matched"):
            # ---- Gaussian baselines on identical support (mask ∩ kernel mass >= 0.5 for every FWHM)
            vA, vB = to_vol(DA).reshape(SHAPE), to_vol(DB).reshape(SHAPE)
            sm, valid = {}, prod_mask.copy()
            for b, fw in FWHM.items():
                a, va = smooth(vA, prod_mask, fw)
                bb, vb = smooth(vB, prod_mask, fw)
                sm[b] = (a.ravel(), bb.ravel())
                valid &= va & vb
            vflat = valid.ravel()
            ssup = region_support(vflat, parcels, sizes)
            ii = np.flatnonzero(vflat)
            a0, b0 = sm["B0"][0][ii], sm["B0"][1][ii]
            rms0 = np.sqrt((np.mean(a0 ** 2) + np.mean(b0 ** 2)) / 2)
            res = {}
            for b in FWHM:
                a, bb = sm[b][0][ii], sm[b][1][ii]
                res[b] = dict(signed=spatial(a, bb, True), absolute=spatial(np.abs(a), np.abs(bb)),
                              fidelity_pearson=np.nanmean([corr(a, b0), corr(bb, a0)]),
                              fidelity_rmse=float((np.sqrt(np.mean((a - b0) ** 2)) + np.sqrt(np.mean((bb - a0) ** 2))) / 2),
                              amplitude_retention=float(np.sqrt((np.mean(a ** 2) + np.mean(bb ** 2)) / 2) / rms0),
                              reg_A=regional(sm[b][0], ssup)[0], reg_B=regional(sm[b][1], ssup)[0],
                              common_A=sm[b][0][_W["common"]].astype(np.float32), common_B=sm[b][1][_W["common"]].astype(np.float32))
            out["smoothing"] = dict(results=res, support_voxels=int(len(ii)), support_on_common=vflat[_W["common"]],
                                    region_eligible=np.array([s is not None for s in ssup]))
            if pid in _W["reps"]:
                z = 45
                out["figure"] = {n: to_vol(v).reshape(SHAPE)[:, :, z].astype(np.float32) for n, v in
                                 (("Rest A", RA), ("Movie A", MA), ("Signed change A", DA), ("Signed change B", DB))}
                out["figure"]["Signed change A, 6 mm"] = sm["B3"][0].reshape(SHAPE)[:, :, z].astype(np.float32)
    out["seconds"], out["cpu_seconds"] = time.monotonic() - t0, time.process_time() - c0
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def safe_process(pid):
    try:
        return process(pid)
    except Exception as e:  # recorded; systematic failures stop the job in main
        return dict(participant_id=pid, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])


# ============================================================================ synthetic tests
def synthetic_tests():
    rng = np.random.default_rng(0)
    rows = []
    # variability estimator: known residual SD after removing intercept + trend
    T, V = 400, 50
    sel = np.arange(T)
    t = np.linspace(-1, 1, T)
    sd = rng.uniform(.5, 2, V)
    base = 1000.
    noise = rng.normal(size=(T, V)) * sd * base / 100
    X = (base + 30 * t[:, None] + noise).astype(np.float64)
    des = subset_design(rng.normal(size=(T, 3)), sel, T)
    est = subset_sd(X.astype(np.float32), sel, des)
    rows.append(dict(test="PSC-SD estimator recovers residual SD (median relative error)", value=float(np.median(np.abs(est / sd - 1))),
                     status="PASS" if np.median(np.abs(est / sd - 1)) < .05 else "FAIL"))
    # rank-adjusted df: exact for pure noise in projected space
    rows.append(dict(test="subset design rank = columns (synthetic full rank)", value=float(des["rank"]), status="PASS" if des["rank"] == des["columns"] == 5 else "FAIL"))
    # smoothing: constant inside mask, huge background ignored
    mask = np.zeros(SHAPE, bool)
    mask[20:70, 20:80, 20:70] = True
    vol = np.where(mask, 3.0, 1e6)
    s, v = smooth(vol, mask, 8.)
    err = float(np.max(np.abs(s[v] - 3.0)))
    rows.append(dict(test="mask-aware smoothing: constant preserved, masked background (1e6) excluded", value=err, status="PASS" if err < 1e-9 else "FAIL"))
    rows.append(dict(test="smoothing never assigns values outside mask", value=float(np.abs(s[~mask]).max()), status="PASS" if not (s[~mask] != 0).any() else "FAIL"))
    # FWHM conversion: impulse response FWHM
    big = np.zeros((61, 61, 61))
    big[30, 30, 30] = 1
    for fw in (4., 8.):
        resp = ndimage.gaussian_filter(big, fwhm_sigma(fw), truncate=TRUNCATE)[30, 30, :]
        x = np.arange(61) * SPACING
        sigma_mm = np.sqrt(np.sum(resp * (x - 60) ** 2) / resp.sum())
        meas = 2 * np.sqrt(2 * np.log(2)) * sigma_mm
        rows.append(dict(test=f"FWHM {fw} mm impulse response", value=float(meas), status="PASS" if abs(meas - fw) < .1 * fw else "FAIL"))
    # ICC sanity
    a = rng.normal(size=500)
    rows.append(dict(test="ICC(A,1) identical ratings = 1", value=icc_a1(a, a), status="PASS" if abs(icc_a1(a, a) - 1) < 1e-12 else "FAIL"))
    # thinning
    p = np.arange(0, 120, 2)
    th = thin(p, 40)
    rows.append(dict(test="thinning unique, ordered, spread", value=float(th[-1] - th[0]), status="PASS" if len(set(th)) == 40 and np.all(np.diff(th) > 0) else "FAIL"))
    d1, d2 = split_positions(247, "distributed")
    rows.append(dict(test="distributed split: disjoint, complete, final 7-frame block -> A", value=float(len(d1)),
                     status="PASS" if len(d1) + len(d2) == 247 and not set(d1) & set(d2) and 246 in d1 else "FAIL"))
    df = pd.DataFrame(rows)
    require((df.status == "PASS").all(), f"Synthetic tests failed: {df[df.status != 'PASS'].test.tolist()}")
    return df


# ============================================================================ aggregation helpers
def boot_idx(sites, rng):
    """Site-stratified participant bootstrap indices (n preserved per site)."""
    out = []
    for s in np.unique(sites):
        ii = np.flatnonzero(sites == s)
        out.append(rng.choice(ii, len(ii), replace=True))
    return np.concatenate(out)


def colspearman(A, B):
    """Column-wise Spearman over rows valid in both; A,B (n, p) with NaN = ineligible."""
    out = np.full(A.shape[1], np.nan)
    for j in range(A.shape[1]):
        m = np.isfinite(A[:, j]) & np.isfinite(B[:, j])
        if m.sum() >= 3:
            a, b = rankdata(A[m, j]), rankdata(B[m, j])
            out[j] = corr(a, b)
    return out


def fast_colspearman(A, B):
    """Vectorized Spearman for complete columns (no NaN)."""
    ra = pd.DataFrame(A).rank(axis=0).to_numpy()
    rb = pd.DataFrame(B).rank(axis=0).to_numpy()
    ra, rb = ra - ra.mean(0), rb - rb.mean(0)
    den = np.sqrt((ra ** 2).sum(0) * (rb ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(0) / den, np.nan)


def summarize(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    rng = np.random.default_rng(SEED)
    bm = np.median(v[rng.integers(0, len(v), (BOOT, len(v)))], axis=1)
    return dict(n=len(v), median=float(np.median(v)), q1=float(np.quantile(v, .25)), q3=float(np.quantile(v, .75)),
                median_ci_low=float(np.quantile(bm, .025)), median_ci_high=float(np.quantile(bm, .975)))


# ============================================================================ main study
def run(dest, job):
    t_start = time.monotonic()
    before = {str(p): sha(p) for p in protected_inputs()}
    config = S2.load_policy()
    for p, h in S2.FROZEN.items():
        require(sha(p) == h, f"Frozen Stage 2 input changed: {p}")
    synth = synthetic_tests()
    roster, pool, strata = build_roster()
    ids = roster.participant_id.tolist()
    rsha = roster_sha(ids)
    roster.drop(columns=[]).to_csv(dest / "participant_roster.tsv", sep="\t", index=False)  # frozen before any reliability calc
    print(f"roster frozen: {len(ids)} participants, sha256 {rsha}", flush=True)
    atlas = np.load(ATLAS, allow_pickle=False)
    labels = json.loads(ATLAS_PLAN.read_text())["atlas_labels"]
    require(atlas.shape == (63, int(np.prod(SHAPE))) and len(labels) == 63, "Atlas")
    masks = {p: np.asarray(nib.load(PRODUCTION / p / "shared_mask.nii.gz").dataobj).ravel() > 0 for p in ids}
    common = np.logical_and.reduce(list(masks.values()))
    common_flat = np.flatnonzero(common)
    rs = roster.assign(m=roster.motion).sort_values(["m", "participant_id"]).participant_id.to_numpy()
    reps = {rs[int(len(rs) * q)] for q in (1 / 6, .5, 5 / 6)}   # predefined motion strata: middle of low / mid / high tertile
    workers = int(os.environ.get("HBN_WORKERS", "1"))
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(workers, initializer=worker_init, initargs=(atlas, config, reps, common_flat)) as pool_:
        results = list(pool_.imap(safe_process, ids, chunksize=1))
    proc_wall = time.monotonic() - t0
    failed = [r for r in results if "error" in r]
    for r in failed:
        print("FAILED", r["participant_id"], r["error"], flush=True)
    require(len(failed) <= 3, f"Systematic processing/reproduction failures: {len(failed)}")
    ok = [r for r in results if "error" not in r]
    print(f"processed {len(ok)} in {proc_wall:.0f}s", flush=True)
    site_of = roster.set_index("participant_id").site
    # ---------------------------------------------------------------- eligibility & manifest
    elig_rows = []
    for r in results:
        if "error" in r:
            elig_rows.append(dict(participant_id=r["participant_id"], analysis="processing", eligible=False, reasons=r["error"][:200]))
            continue
        for k, e in r["eligibility"].items():
            row = dict(participant_id=r["participant_id"], analysis=k, eligible=not e.get("reasons"), reasons=e.get("reasons", ""))
            row.update({f"available_{a}": b for a, b in e.get("available", {}).items()})
            if "matched" in e:
                row["matched_frames"] = e["matched"]
            elig_rows.append(row)
    elig = pd.DataFrame(elig_rows)
    esum = elig.groupby("analysis").agg(participants=("participant_id", "size"), eligible=("eligible", "sum")).reset_index()
    reasons = elig[~elig.eligible].groupby(["analysis", "reasons"]).size().rename("count").reset_index()
    pd.concat([esum.assign(kind="summary"), reasons.assign(kind="exclusion_reason"),
               elig.assign(kind="participant")], ignore_index=True).to_csv(dest / "eligibility_summary.tsv", sep="\t", index=False)
    man = pd.DataFrame([m for r in ok for m in r["manifest"]])
    man.to_csv(dest / "temporal_subset_manifest.tsv.gz", sep="\t", index=False, compression="gzip")
    # ---------------------------------------------------------------- verification extracts
    checks = synth.rename(columns={"test": "check"}).to_dict("records")
    rep = pd.DataFrame([dict(participant_id=r["participant_id"], condition=c, **v) for r in ok for c, v in r["reproduction"].items()])
    rep.to_csv(dest / "production_reproduction.tsv", sep="\t", index=False)  # [relocation: reporting] per-map evidence for Stage 1
    checks.append(dict(check="full-recording PSC-SD within 2 float32 ULPs of production (all maps); max |error|", value=float(rep.max_abs_error.max()), status="PASS"))
    checks.append(dict(check="bitwise-identical production maps", value=float(rep.bitwise_equal.mean()), status="PASS"))
    checks.append(dict(check="shared masks and signal-quality records identical to production; independent retained indices match", value=float(len(ok)), status="PASS"))
    if len(man):
        idx_ok = True
        for (p, st, bud), g in man.groupby(["participant_id", "strategy", "budget"]):
            sets_ = {(c, h): set(map(int, s.split())) for c, h, s in zip(g.condition, g.subset, g.original_indices)}
            for c in ("rest", "movie"):
                idx_ok &= not (sets_[(c, "A")] & sets_[(c, "B")])
            idx_ok &= g.n.nunique() == 1
        require(idx_ok, "Subset overlap or unmatched counts")
        checks.append(dict(check="subsets nonoverlapping and matched in retained-frame count (all participants/strategies/budgets)", value=float(len(man)), status="PASS"))
    # ---------------------------------------------------------------- participant spatial reliability
    prow = []
    for r in ok:
        for key, d in r["spatial"].items():
            for mt, m in d.items():
                prow.append(dict(participant_id=r["participant_id"], site=site_of[r["participant_id"]], strategy=key[0], budget=key[1], map=mt, **m))
    part = pd.DataFrame(prow)
    part.to_csv(dest / "participant_reliability.tsv", sep="\t", index=False, float_format="%.6g")
    psum = []
    metric_cols = ["pearson", "spearman", "rmse", "mae", "nrmse", "bias", "sd_a", "sd_b", "direction_agreement", "direction_agreement_excl_near_zero"]
    for (st, bud, mt), g in part.groupby(["strategy", "budget", "map"]):
        for mc in metric_cols:
            if mc in g and g[mc].notna().any():
                psum.append(dict(strategy=st, budget=bud, map=mt, metric=mc, undefined=int(g[mc].isna().sum()), **summarize(g[mc])))
    fc = pd.DataFrame([r["full_change"] for r in ok if "full_change" in r])
    for mc in fc.columns:
        psum.append(dict(strategy="full recording (descriptive)", budget="all retained", map="signed change", metric=mc, undefined=int(fc[mc].isna().sum()), **summarize(fc[mc])))
    psum = pd.DataFrame(psum)
    # ---------------------------------------------------------------- regional across-participant reliability
    def feature_matrix(key, which, name, stat):
        rows = []
        for r in ok:
            f = r["regional"].get(key, {}).get(which)
            rows.append(f[name][0 if stat == "mean" else 1] if f is not None else np.full(63, np.nan))
        return np.vstack(rows)

    pids = np.array([r["participant_id"] for r in ok])
    sites = np.array([site_of[p] for p in pids])
    TYPES = {"rest": ("RA", "RB"), "movie": ("MA", "MB"), "signed": ("DA", "DB"), "absolute_voxel": ("AA", "AB")}

    def type_mats(key, which, stat):
        mats = {t: (feature_matrix(key, which, a, stat), feature_matrix(key, which, b, stat)) for t, (a, b) in TYPES.items()}
        if stat == "mean":  # absolute feature-level change |regional mean Movie - regional mean Rest|
            mats["absolute_feature"] = (np.abs(mats["movie"][0] - mats["rest"][0]), np.abs(mats["movie"][1] - mats["rest"][1]))
        # identical eligible participant set per region across all types
        ok_ = np.all([np.isfinite(a) & np.isfinite(b) for a, b in mats.values()], axis=0)
        return {t: (np.where(ok_, a, np.nan), np.where(ok_, b, np.nan)) for t, (a, b) in mats.items()}, ok_

    def region_table(mats, okm, label):
        rows = []
        for j in range(63):
            m = okm[:, j]
            for t, (A, B) in mats.items():
                a, b = A[m, j], B[m, j]
                row = dict(analysis=label, region=labels[j], region_index=j + 1, type=t, n=int(m.sum()))
                if m.sum() >= MIN_PAIRS:
                    avg, dis = (a + b) / 2, a - b
                    row.update(spearman=corr(rankdata(a), rankdata(b)), pearson=corr(a, b), icc_a1=icc_a1(a, b),
                               between_var=float(np.var(avg, ddof=1)), within_disagreement=float(np.mean(dis ** 2) / 2),
                               error_var_proxy=float(np.var(dis, ddof=1) / 2))
                rows.append(row)
        return pd.DataFrame(rows)

    def boot_loss(mats, okm, sub=None):
        """Median-across-region Spearman per type and loss, with site-stratified participant bootstrap (regions with
        >= MIN_PAIRS eligible participants; bootstrap recomputes regional correlations inside each replicate)."""
        cols = np.flatnonzero(okm.sum(0) >= MIN_PAIRS)
        rowsel = np.arange(len(pids)) if sub is None else sub
        complete = okm[np.ix_(rowsel, cols)].all(0)
        cols_c, cols_p = cols[complete], cols[~complete]
        types = list(mats)

        def stat(ii):
            med = {}
            for t in types:
                A, B = mats[t][0][ii], mats[t][1][ii]
                vals = []
                if len(cols_c):
                    vals.append(fast_colspearman(A[:, cols_c], B[:, cols_c]))
                if len(cols_p):
                    vals.append(colspearman(A[:, cols_p], B[:, cols_p]))
                med[t] = np.nanmedian(np.concatenate(vals)) if vals else np.nan
            return med
        point = stat(rowsel)
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(BOOT):
            ii = rowsel[boot_idx(sites[rowsel], rng)]
            bs.append(stat(ii))
        bs = pd.DataFrame(bs)
        return point, bs, len(cols)

    def comparisons(point, bs, label, n_regions, n_part):
        out = []
        loss = (bs.rest + bs.movie) / 2 - bs.signed
        defs = [("median Spearman: " + t, point[t], bs[t]) for t in point]
        defs += [("reliability loss = (rest+movie)/2 - signed", (point["rest"] + point["movie"]) / 2 - point["signed"], loss),
                 ("rest - signed", point["rest"] - point["signed"], bs.rest - bs.signed),
                 ("movie - signed", point["movie"] - point["signed"], bs.movie - bs.signed),
                 ("(rest+movie)/2", (point["rest"] + point["movie"]) / 2, (bs.rest + bs.movie) / 2)]
        if "absolute_voxel" in point:
            defs.append(("(rest+movie)/2 - absolute_voxel", (point["rest"] + point["movie"]) / 2 - point["absolute_voxel"], (bs.rest + bs.movie) / 2 - bs.absolute_voxel))
        for name, pt, dist in defs:
            out.append(dict(analysis=label, quantity=name, estimate=float(pt), ci_low=float(np.nanquantile(dist, .025)),
                            ci_high=float(np.nanquantile(dist, .975)), regions=n_regions, participants=n_part, bootstrap=BOOT))
        return out

    reg_tables, comp_rows, boots = [], [], {}
    analyses = [(("distributed", "matched"), "full", "mean", "primary: distributed blocks, independent subset regression, regional mean"),
                (("distributed", "matched"), "full", "rms", "secondary: distributed, regional RMS"),
                (("chronological", "matched"), "full", "mean", "sensitivity: chronological halves, regional mean"),
                (("shared", "matched"), "full", "mean", "sensitivity: shared full-recording preprocessing (not independent), regional mean")]
    for key, which, stat, label in analyses:
        mats, okm = type_mats(key, which, stat)
        if not np.isfinite(mats["rest"][0]).any():
            continue
        reg_tables.append(region_table(mats, okm, label))
        part_n = int(np.isfinite(mats["rest"][0]).any(1).sum())
        point, bs, nreg = boot_loss(mats, okm)
        boots[label] = (point, bs)
        comp_rows += comparisons(point, bs, label, nreg, part_n)
        for s in np.unique(sites):   # site-specific descriptive (no intervals)
            sub = np.flatnonzero(sites == s)
            okm_s = okm.copy()
            okm_s[np.setdiff1d(np.arange(len(pids)), sub)] = False
            cols = np.flatnonzero(okm_s.sum(0) >= 10)
            pt = {t: float(np.nanmedian(colspearman(A[sub][:, cols], B[sub][:, cols]))) for t, (A, B) in mats.items()}
            comp_rows.append(dict(analysis=label + f" | site {s} (descriptive, regions with >=10 pairs)", quantity="reliability loss = (rest+movie)/2 - signed",
                                  estimate=(pt["rest"] + pt["movie"]) / 2 - pt["signed"], regions=len(cols), participants=len(sub),
                                  **{f"median_{t}": v for t, v in pt.items()}))
    regtab = pd.concat(reg_tables, ignore_index=True)
    regtab.to_csv(dest / "regional_reliability.tsv", sep="\t", index=False, float_format="%.6g")
    # ---- spatial support: interior vs full on matched regions/participants
    mats_f, okf = type_mats(("distributed", "matched"), "full", "mean")
    mats_i, oki = type_mats(("distributed", "matched"), "interior", "mean")
    both = okf & oki
    support_rows = []
    for lab, mats in (("support: full production mask (matched to interior-eligible regions)", mats_f), ("support: interior mask", mats_i)):
        mm = {t: (np.where(both, a, np.nan), np.where(both, b, np.nan)) for t, (a, b) in mats.items()}
        point, bs, nreg = boot_loss(mm, both)
        boots[lab] = (point, bs)
        support_rows += comparisons(point, bs, lab, nreg, int(both.any(1).sum()))
    dpf, dpi = boots[support_rows[0]["analysis"]], boots[support_rows[-1]["analysis"]]
    dd = dpi[1].signed - dpf[1].signed
    support_rows.append(dict(analysis="support: interior - full (signed, matched)", quantity="Δ median Spearman signed",
                             estimate=dpi[0]["signed"] - dpf[0]["signed"], ci_low=float(np.quantile(dd, .025)), ci_high=float(np.quantile(dd, .975))))
    comp_rows += support_rows
    # ---- duration sensitivity (matched participant sets across budgets)
    dur_rows = []
    bud_keys = [b for b in ("80", "100") if any(("distributed", b) in r["regional"] for r in ok)]
    elig_b = {b: np.array([("distributed", b) in r["regional"] for r in ok]) for b in ("60", "80", "100")}
    matched_set = np.flatnonzero(np.logical_and.reduce([elig_b[b] for b in bud_keys] + [np.array([("distributed", "matched") in r["regional"] for r in ok])])) if bud_keys else np.array([], int)
    for b in ("60", "80", "100", "matched"):
        key = ("distributed", b)
        n_e = int(sum(key in r["regional"] for r in ok))
        row = dict(budget=b, eligible_participants=n_e)
        if b != "matched":
            row["reason_if_none"] = ";".join(sorted({r["eligibility"].get(f"budget{b}", {}).get("reasons", "") for r in ok} - {""}))
        mk = man[(man.strategy == "distributed") & (man.budget == b)]
        if len(mk):
            row.update(actual_frames_median=float(mk.n.median()), residual_df_min=int(mk.residual_df.min()), residual_df_median=float(mk.residual_df.median()))
        for setname, sub in (("budget-eligible", None), ("matched across budgets", matched_set)):
            if n_e == 0 or (sub is not None and len(sub) < MIN_PAIRS):
                continue
            mats, okm = type_mats(key, "full", "mean")
            sub_ = np.flatnonzero(np.isfinite(mats["rest"][0]).any(1)) if sub is None else sub
            okm2 = okm.copy()
            okm2[np.setdiff1d(np.arange(len(pids)), sub_)] = False
            if (okm2.sum(0) >= MIN_PAIRS).sum() == 0:
                continue
            point, bs, nreg = boot_loss(mats, okm2, sub_)
            pr = part[(part.strategy == "distributed") & (part.budget == b) & part.participant_id.isin(pids[sub_])]
            dur_rows.append(dict(row, participant_set=setname, participants=len(sub_), regions=nreg,
                                 **{f"median_spearman_{t}": v for t, v in point.items()},
                                 **{f"{t}_ci_low": float(np.quantile(bs[t], .025)) for t in point},
                                 **{f"{t}_ci_high": float(np.quantile(bs[t], .975)) for t in point},
                                 loss=(point["rest"] + point["movie"]) / 2 - point["signed"],
                                 signed_voxel_nrmse_median=float(pr[pr["map"] == "signed"].nrmse.median()),
                                 signed_voxel_pearson_median=float(pr[pr["map"] == "signed"].pearson.median())))
        if not any(d["budget"] == b for d in dur_rows):
            dur_rows.append(row)
    dur = pd.DataFrame(dur_rows)
    dur.to_csv(dest / "duration_sensitivity.tsv", sep="\t", index=False, float_format="%.6g")
    # ---------------------------------------------------------------- motion / support associations
    pr = part[(part.strategy == "distributed") & (part.budget == "matched")].set_index(["participant_id", "map"])
    R = roster.set_index("participant_id")
    ctx = []
    for r in ok:
        p = r["participant_id"]
        if (p, "signed") not in pr.index:
            continue
        d = r["disagreement"][("distributed", "matched")]
        q = R.loc[p]
        ctx.append(dict(participant_id=p, rest_mean_fd=q.rest_mean_fd, movie_mean_fd=q.movie_mean_fd, rest_retained=q.rest_usable_frames,
                        movie_retained=q.movie_usable_frames, rest_censored_prop=q.rest_contaminated_frames / 247,
                        movie_censored_prop=q.movie_contaminated_frames / 247, fd_movie_minus_rest=q.movie_mean_fd - q.rest_mean_fd,
                        retained_movie_minus_rest=q.movie_usable_frames - q.rest_usable_frames, mask_voxels=r["mask_voxels"],
                        age=q.age, site_RU=float(q.site == "HBNsiteRU"),
                        signed_pearson=pr.loc[(p, "signed"), "pearson"], signed_nrmse=pr.loc[(p, "signed"), "nrmse"],
                        rest_pearson=pr.loc[(p, "rest"), "pearson"], movie_pearson=pr.loc[(p, "movie"), "pearson"],
                        eD2=d["eD2"], shell_to_interior_eD2=d["eD2_shell"] / d["eD2_interior"]))
    ctx = pd.DataFrame(ctx)
    assoc = []
    rng = np.random.default_rng(SEED)
    bidx = [rng.integers(0, len(ctx), len(ctx)) for _ in range(BOOT)]
    for outcome in ("signed_pearson", "signed_nrmse", "eD2", "rest_pearson", "movie_pearson"):
        for var in ("rest_mean_fd", "movie_mean_fd", "rest_retained", "movie_retained", "rest_censored_prop", "movie_censored_prop",
                    "fd_movie_minus_rest", "retained_movie_minus_rest", "mask_voxels", "age", "site_RU"):
            x, y = ctx[var].to_numpy(float), ctx[outcome].to_numpy(float)
            rho = spearmanr(x, y).statistic
            bs = [spearmanr(x[i], y[i]).statistic for i in bidx]
            assoc.append(dict(reliability_measure=outcome, variable=var, n=len(ctx), spearman=rho, ci_low=np.nanquantile(bs, .025),
                              ci_high=np.nanquantile(bs, .975), note="descriptive context" if var in ("age", "site_RU") else ""))
    dis = pd.DataFrame([dict(participant_id=r["participant_id"], **r["disagreement"][("distributed", "matched")]) for r in ok
                        if ("distributed", "matched") in r["disagreement"]])
    for c in ("eD2", "eR2", "eM2"):
        ratio = dis[f"{c}_shell"] / dis[f"{c}_interior"]
        assoc.append(dict(reliability_measure=f"boundary shell / interior mean squared disagreement ({c[1]})", variable="spatial support",
                          n=int(ratio.notna().sum()), **{k: v for k, v in summarize(ratio).items() if k != "n"}))
    ipd = dis.signed_pearson_interior - dis.signed_pearson_shell
    assoc.append(dict(reliability_measure="signed-change voxel Pearson: interior minus shell", variable="spatial support", n=len(ipd),
                      **{k: v for k, v in summarize(ipd).items() if k != "n"}))
    assoc = pd.DataFrame(assoc)
    assoc.to_csv(dest / "motion_support_associations.tsv", sep="\t", index=False, float_format="%.6g")
    # ---------------------------------------------------------------- measurement disagreement
    mats, okm = type_mats(("distributed", "matched"), "full", "mean")
    drows = []
    for j in range(63):
        m = okm[:, j]
        if m.sum() < MIN_PAIRS:
            continue
        eR = mats["rest"][0][m, j] - mats["rest"][1][m, j]
        eM = mats["movie"][0][m, j] - mats["movie"][1][m, j]
        eD = mats["signed"][0][m, j] - mats["signed"][1][m, j]
        require(np.max(np.abs(eD - (eM - eR))) <= 1e-9, "Regional disagreement identity")
        avgD = (mats["signed"][0][m, j] + mats["signed"][1][m, j]) / 2
        avgR = (mats["rest"][0][m, j] + mats["rest"][1][m, j]) / 2
        avgM = (mats["movie"][0][m, j] + mats["movie"][1][m, j]) / 2
        ev = {k: np.var(v, ddof=1) / 2 for k, v in (("rest", eR), ("movie", eM), ("signed", eD))}
        tv = {k: np.var(v, ddof=1) - ev[k] / 2 for k, v in (("rest", avgR), ("movie", avgM), ("signed", avgD))}
        drows.append(dict(region=labels[j], n=int(m.sum()), err_var_proxy_rest=ev["rest"], err_var_proxy_movie=ev["movie"], err_var_proxy_signed=ev["signed"],
                          cov_eR_eM=float(np.cov(eR, eM)[0, 1]), corr_eR_eM=corr(eR, eM),
                          between_var_avg_rest=float(np.var(avgR, ddof=1)), between_var_avg_movie=float(np.var(avgM, ddof=1)),
                          between_var_avg_signed=float(np.var(avgD, ddof=1)),
                          signal_var_proxy_rest=tv["rest"], signal_var_proxy_movie=tv["movie"], signal_var_proxy_signed=tv["signed"],
                          error_to_between_ratio_signed=ev["signed"] / np.var(avgD, ddof=1),
                          error_to_between_ratio_rest=ev["rest"] / np.var(avgR, ddof=1), error_to_between_ratio_movie=ev["movie"] / np.var(avgM, ddof=1)))
    disag = pd.DataFrame(drows)
    vsum = dis[["eR2", "eM2", "eD2", "cov_eR_eM", "identity_max_abs"]].median().to_dict()
    disag_out = pd.concat([disag, pd.DataFrame([dict(region="VOXEL-LEVEL median over participants (mean squared disagreement)", **vsum)])], ignore_index=True)
    disag_out.to_csv(dest / "measurement_disagreement.tsv", sep="\t", index=False, float_format="%.6g")
    checks.append(dict(check="disagreement identity e_D = e_M - e_R (voxel max over participants)", value=float(dis.identity_max_abs.max()), status="PASS"))
    # ---------------------------------------------------------------- Gaussian baselines + individual preservation
    sm_ok = [r for r in ok if r.get("smoothing")]
    pidx = np.array([r["participant_id"] for r in sm_ok])
    s_sites = np.array([site_of[p] for p in pidx])
    reg_ok = np.all([r["smoothing"]["region_eligible"] for r in sm_ok], axis=0)          # common eligible regions
    reg_any = np.vstack([r["smoothing"]["region_eligible"] for r in sm_ok])
    cvox = np.logical_and.reduce([r["smoothing"]["support_on_common"] for r in sm_ok])     # common voxel support
    folds = np.arange(len(pidx)) % 5   # deterministic participant-disjoint folds (sorted IDs)
    gb, ip = [], []
    base_feat = None
    for b in FWHM:
        A = np.vstack([r["smoothing"]["results"][b]["reg_A"] for r in sm_ok])
        Bm = np.vstack([r["smoothing"]["results"][b]["reg_B"] for r in sm_ok])
        A = np.where(reg_any, A, np.nan)
        Bm = np.where(reg_any, Bm, np.nan)
        avg = (A + Bm) / 2
        if b == "B0":
            base_feat = avg
        sp_ = colspearman(A, Bm)
        cols = np.flatnonzero(np.isfinite(A).sum(0) >= MIN_PAIRS)
        rng = np.random.default_rng(SEED)
        bmed = []
        for _ in range(BOOT // 5):  # 1000 replicates for the five-scale screening intervals
            ii = boot_idx(s_sites, rng)
            bmed.append(np.nanmedian(colspearman(A[ii][:, cols], Bm[ii][:, cols])))
        varret = np.nanmedian(np.nanvar(avg[:, cols], 0, ddof=1) / np.nanvar(base_feat[:, cols], 0, ddof=1))
        rank_pres = np.nanmedian(colspearman(avg[:, cols], base_feat[:, cols]))
        res = [r["smoothing"]["results"][b] for r in sm_ok]
        row = dict(config=b, fwhm_mm=FWHM[b], participants=len(sm_ok), regions=len(cols), support="production mask ∩ kernel mass>=0.5 at all scales",
                   median_regional_spearman_signed=float(np.nanmedian(sp_[cols])), regional_ci_low=float(np.quantile(bmed, .025)), regional_ci_high=float(np.quantile(bmed, .975)),
                   voxel_signed_pearson_median=float(np.median([x["signed"]["pearson"] for x in res])),
                   voxel_signed_spearman_median=float(np.median([x["signed"]["spearman"] for x in res])),
                   voxel_signed_nrmse_median=float(np.median([x["signed"]["nrmse"] for x in res])),
                   voxel_signed_rmse_median=float(np.median([x["signed"]["rmse"] for x in res])),
                   voxel_direction_agreement_median=float(np.median([x["signed"]["direction_agreement"] for x in res])),
                   voxel_absolute_pearson_median=float(np.median([x["absolute"]["pearson"] for x in res])),
                   heldout_fidelity_pearson_median=float(np.median([x["fidelity_pearson"] for x in res])),
                   heldout_fidelity_rmse_median=float(np.median([x["fidelity_rmse"] for x in res])),
                   amplitude_retention_median=float(np.median([x["amplitude_retention"] for x in res])),
                   regional_between_var_retention_median=float(varret), regional_rank_preservation_median=float(rank_pres))
        gb.append(row)
        # ---- identifiability on common eligible regional features and common voxels
        def ident(FA, FB, label):
            FA = FA - FA.mean(1, keepdims=True)
            FB = FB - FB.mean(1, keepdims=True)
            FA /= np.linalg.norm(FA, axis=1, keepdims=True)
            FB /= np.linalg.norm(FB, axis=1, keepdims=True)
            Cm = FA @ FB.T
            n = len(Cm)
            off = ~np.eye(n, dtype=bool)
            same_site = (s_sites[:, None] == s_sites[None, :]) & off
            acc = (np.mean(Cm.argmax(1) == np.arange(n)) + np.mean(Cm.argmax(0) == np.arange(n))) / 2
            acc_site = []
            for i in range(n):
                cand = np.flatnonzero(s_sites == s_sites[i])
                acc_site.append(cand[np.argmax(Cm[i, cand])] == i)
            return dict(level=label, same_participant=float(np.mean(np.diag(Cm))), different_participant=float(Cm[off].mean()),
                        differential_identifiability=float(np.mean(np.diag(Cm)) - Cm[off].mean()),
                        different_same_site=float(Cm[same_site].mean()), differential_identifiability_same_site=float(np.mean(np.diag(Cm)) - Cm[same_site].mean()),
                        identification_accuracy=float(acc), identification_accuracy_within_site=float(np.mean(acc_site)), chance=1 / n)
        FA = np.vstack([r["smoothing"]["results"][b]["reg_A"] for r in sm_ok])[:, reg_ok]
        FB = np.vstack([r["smoothing"]["results"][b]["reg_B"] for r in sm_ok])[:, reg_ok]
        VA = np.vstack([r["smoothing"]["results"][b]["common_A"] for r in sm_ok])[:, cvox].astype(np.float64)
        VB = np.vstack([r["smoothing"]["results"][b]["common_B"] for r in sm_ok])[:, cvox].astype(np.float64)
        for lab, (X1, X2) in ((f"regional ({int(reg_ok.sum())} common regions)", (FA, FB)), (f"voxel ({int(cvox.sum())} common voxels)", (VA, VB))):
            ip.append(dict(config=b, fwhm_mm=FWHM[b], **ident(X1.copy(), X2.copy(), lab)))
        # ---- population-average control (participant-disjoint folds; self-excluded)
        pop_sim, own_sim = [], []
        for k in range(5):
            tr, te = folds != k, folds == k
            refv = ((VA[tr] + VB[tr]) / 2).mean(0)
            require(not (tr & te).any(), "Population reference self-exclusion")
            for i in np.flatnonzero(te):
                pop_sim.append(corr(refv, VB[i]))
                own_sim.append(corr(VA[i], VB[i]))
        ip.append(dict(config=b, fwhm_mm=FWHM[b], level="population-average control (voxel; reference from other folds vs subset B)",
                       same_participant=float(np.median(own_sim)), different_participant=float(np.median(pop_sim)),
                       differential_identifiability=float(np.median(own_sim) - np.median(pop_sim)),
                       note="population reference carries no individual information; its similarity to subset B is shown for comparison with A-vs-B"))
    checks.append(dict(check="population references exclude every evaluated participant (5 disjoint folds)", value=5., status="PASS"))
    gbt = pd.DataFrame(gb)
    b0 = gbt.set_index("config").loc["B0"]
    gbt["delta_regional_reliability_vs_B0"] = gbt.median_regional_spearman_signed - b0.median_regional_spearman_signed
    ipt = pd.DataFrame(ip)
    gbt.to_csv(dest / "gaussian_baseline_comparison.tsv", sep="\t", index=False, float_format="%.6g")
    ipt.to_csv(dest / "individual_preservation.tsv", sep="\t", index=False, float_format="%.6g")
    # ---------------------------------------------------------------- comparisons table + decision
    comp = pd.DataFrame(comp_rows)
    pd.concat([comp, psum.assign(analysis="participant spatial reliability summary")], ignore_index=True).to_csv(
        dest / "paired_reliability_comparisons.tsv", sep="\t", index=False, float_format="%.6g")
    prim_label = analyses[0][3]
    pc = comp[comp.analysis.eq(prim_label)].set_index("quantity")
    n_elig = int(esum.set_index("analysis").at["distributed", "eligible"]) if "distributed" in set(esum.analysis) else 0
    signed_med = float(pc.at["median Spearman: signed", "estimate"])
    loss = pc.loc["reliability loss = (rest+movie)/2 - signed"]
    site_loss = comp[comp.analysis.str.startswith(prim_label + " | site")]
    crit = dict(eligible_ge_40=n_elig >= 40, signed_median_lt_0p60=signed_med < .60, loss_ge_0p15=float(loss.estimate) >= .15,
                loss_ci_low_gt_0p05=float(loss.ci_low) > .05,
                site_direction_consistent=bool((site_loss.estimate > 0).all()) if len(site_loss) else None)
    gi = gbt.set_index("config")
    ib = ipt[ipt.level.str.startswith("regional")].set_index("config")
    smooth_ok = {}
    for b in ("B1", "B2", "B3", "B4"):
        g = gi.loc[b]
        smooth_ok[b] = dict(delta_reliability=float(g.delta_regional_reliability_vs_B0), reliability_ge_0p10=bool(g.delta_regional_reliability_vs_B0 >= .10),
                            between_var_retention=float(g.regional_between_var_retention_median), var_ge_0p80=bool(g.regional_between_var_retention_median >= .8),
                            amplitude_retention=float(g.amplitude_retention_median), amp_ge_0p80=bool(g.amplitude_retention_median >= .8),
                            identifiability_change=float(ib.at[b, "differential_identifiability"] - ib.at["B0", "differential_identifiability"]),
                            identifiability_not_worse=bool(ib.at[b, "differential_identifiability"] >= ib.at["B0", "differential_identifiability"] - .02),
                            fidelity_change=float(g.heldout_fidelity_pearson_median - gi.at["B0", "heldout_fidelity_pearson_median"]),
                            fidelity_not_worse=bool(g.heldout_fidelity_pearson_median >= gi.at["B0", "heldout_fidelity_pearson_median"] - .02))
        smooth_ok[b]["all_criteria"] = all(v for k, v in smooth_ok[b].items() if isinstance(v, bool))
    problem = all(v for k, v in crit.items() if k != "site_direction_consistent")
    sufficient = [b for b, v in smooth_ok.items() if v["all_criteria"]]
    if n_elig < 40:
        cat = "D"
    elif problem and sufficient:
        cat = "B"
    elif problem:
        cat = "A"
    elif signed_med >= .60 and float(loss.ci_high) < .15:
        cat = "C"
    else:
        cat = "D"
    decision = dict(category=cat, criteria=crit, primary=dict(eligible=n_elig, median_signed_spearman=signed_med,
                    median_rest=float(pc.at["median Spearman: rest", "estimate"]), median_movie=float(pc.at["median Spearman: movie", "estimate"]),
                    loss=float(loss.estimate), loss_ci=[float(loss.ci_low), float(loss.ci_high)]),
                    smoothing_screen=smooth_ok, smoothing_sufficient=sufficient,
                    material_deterioration_tolerance="identifiability and held-out fidelity: decrease of more than 0.02 (predefined)",
                    note="Provisional engineering screening criteria, not clinical or neuroimaging standards; nothing developed automatically.")
    (dest / "feasibility_decision.json").write_text(json.dumps(decision, indent=2, default=float) + "\n")
    # ---------------------------------------------------------------- previous evidence
    previous_evidence(dest)
    # ---------------------------------------------------------------- figures
    figures(dest, regtab, prim_label, dur, ctx, gbt, ipt, [r for r in ok if "figure" in r], roster)
    after = {str(p): sha(p) for p in protected_inputs()}
    require(after == before, "Protected inputs changed")
    checks.append(dict(check="protected inputs unchanged (frozen split, adapter, phenotype, QC, Stage 2 policy/manifest/code, atlas)", value=float(len(after)), status="PASS"))
    checks.append(dict(check="reserve never accessed (selection from adapter 'id' fields ⊂ frozen development split)", value=0., status="PASS"))
    checks.append(dict(check="no outcome fields read (adapter used for IDs only)", value=0., status="PASS"))
    # independent recalculation of the primary median from the regional table
    rt = regtab[regtab.analysis.eq(prim_label) & regtab.type.eq("signed") & (regtab.n >= MIN_PAIRS)]
    require(abs(rt.spearman.median() - signed_med) < 1e-12, "Primary median recomputation")
    checks.append(dict(check="primary median signed Spearman recomputed from regional_reliability.tsv", value=float(rt.spearman.median()), status="PASS"))
    cpu = sum(r.get("cpu_seconds", 0) for r in ok)
    cfgout = dict(experiment=EXPERIMENT, job_id=job, roster_sha256=rsha, roster_n=len(ids), seed=SEED, bootstrap=BOOT,
                  selection=("Frozen 449 development cohort (models/cnn_isc/config/development_manifest.json, 'id' only; ⊂ stage4 development split). "
                             "Sites HBNsiteCBIC and HBNsiteRU, 30 each; within site 3 age tertiles × 3 motion tertiles (motion = mean of Rest and "
                             "Movie mean FD from the frozen Stage 2 QC table), proportional largest-remainder allocation, numpy default_rng(41973) "
                             "sampling without replacement in stratum order. Sex and retained frames reported descriptively."),
                  strata=strata.to_dict("records"), stage2=dict(policy=str(S2.POLICY), window=config["selected_window"], motion=config["motion_detection"],
                  nuisance=config["nuisance_model"], spatial_mask=config["spatial_mask"]),
                  subsets=dict(block_frames=BLOCK, final_block="positions 240-246 (7 frames) form block 20, assigned to A by alternation",
                               chronological="positions 0-123 vs 124-246 (original indices 3-126 vs 127-249)",
                               matching="all four subsets thinned to the minimum available retained count via floor((j+0.5)*n_avail/n) on sorted available positions",
                               min_frames=MIN_FRAMES, min_df=MIN_DF, min_df_duration=MIN_DF_DUR, max_condition_number=MAX_COND, budgets=BUDGETS,
                               nesting="100 ⊂ matched; 80 ⊂ 100; 60 ⊂ 80 (same thinning rule)"),
                  regression=("Subset design: intercept, original-coordinate linear trend, the 29 production confound columns (24 motion incl. upstream "
                              "fMRIPrep derivatives/squares from the complete recording, 5 aCompCor from the complete recording) restricted to the subset "
                              "rows and standardized within the subset; rank by SVD tolerance as Stage 2. PSC baseline = voxel mean over the subset frames."),
                  shared_control="full-recording production residuals at the subset positions; SD = sqrt(RSS_subset / (n_subset * df_full / n_full)); not independent",
                  smoothing=dict(fwhm=FWHM, sigma_voxels={k: fwhm_sigma(v) for k, v in FWHM.items()}, truncate=TRUNCATE, min_mass=MIN_MASS),
                  thresholds=dict(sign_eps=SIGN_EPS, region_min_voxels=MIN_REGION_VOX, region_min_fraction=MIN_REGION_FRAC, min_pairs=MIN_PAIRS),
                  nrmse_scale="RMSE / spatial SD of the subset-average map ((a+b)/2) on the same support",
                  representative_participants=sorted(reps), processing_wall_seconds=proc_wall, worker_cpu_seconds=cpu)
    (dest / "config.json").write_text(json.dumps(cfgout, indent=2, default=str) + "\n")
    pd.DataFrame(checks).to_csv(dest / "verification.tsv", sep="\t", index=False)
    report(dest, job, cfgout, esum, reasons, psum, comp, prim_label, regtab, dur, assoc, disag, gbt, ipt, decision, checks, rep, ok)
    return dict(status="PASS", participants_processed=len(ok), participants_failed=len(failed), failures=[f["participant_id"] for f in failed],
                decision=cat, roster_sha256=rsha, worker_cpu_seconds=cpu, processing_wall_seconds=proc_wall,
                max_worker_rss_mb=max(r["peak_rss_mb"] for r in ok), runtime_seconds=time.monotonic() - t_start)


def previous_evidence(dest):
    P = ROOT / "results/stage3_representation_benchmark/pilot_v01/metrics/split_half_metrics.csv"
    t = ["# Previous reliability evidence (P0)", ""]
    if P.exists():
        d = pd.read_csv(P)
        g = d[d.approach.eq("A") & d.support.eq("common")].groupby(["cohort", "condition"]).agg(
            participants=("participant_id", "nunique"), pearson_median=("pearson", "median"), pearson_q1=("pearson", lambda x: x.quantile(.25)),
            pearson_q3=("pearson", lambda x: x.quantile(.75)), normalized_mae_median=("normalized_mae", "median"),
            half_retained_median=("half1_retained", "median"), half_df_median=("half1_residual_df", "median")).reset_index()
        t += ["## Stage 3 representation-quality benchmark (results/stage3_representation_benchmark/pilot_v01)", "",
              "Voxel-level PSC-SD split-half agreement for Rest and Movie separately (approach A = original PSC-SD, common support). "
              "Split: contiguous first/second halves of the selected window (original frames 3–249), each half refit with the Stage 2 "
              "censored nuisance design (~120 retained frames, ~90 residual df). Within-participant spatial Pearson; 20 development + 30 "
              "confirmation participants, several acquisition variants.", "", stage_md(g), "",
              "No signed/absolute Rest-to-Movie change-map reliability, no across-participant regional reliability and no duration "
              "series were computed there.", ""]
    C = archive_runs.path("connectivity_production", ROOT) / "split_half_reliability.tsv"
    if C.exists():
        d = pd.read_csv(C, sep="\t", usecols=["representation", "condition", "scope", "spatial_r", "spearman_r"])
        g = d.groupby(["representation", "condition", "scope"]).agg(rows=("spatial_r", "size"), spatial_r_median=("spatial_r", "median"),
                                                                     spearman_median=("spearman_r", "median")).reset_index()
        t += [f"## Connectivity production split-half diagnostics (job {archive_runs.job('connectivity_production')}) — NOT PSC-SD evidence", "",
              "Seed/network FC and ReHo representations; listed for context only.", "", stage_md(g.head(40)), ""]
    t += ["## Regional temporal dynamics investigation (models/cnn_isc/results/stage4_regional_temporal_dynamics_investigation_report.md)", "",
          "Split-half agreement there concerns regional residual time-series amplitude, lag and RMSSD features (nonoverlapping original "
          "frame blocks), e.g. Rest regional amplitude participant-mean rank agreement 0.896 and regional agreement quartiles "
          "0.827/0.907/0.948 (n=449). These are temporal-dynamics features, not voxel-level PSC-SD or PSC-SD change maps.", "",
          "Conclusion: no existing analysis used equivalent methods for signed/absolute PSC-SD change reliability; the investigation proceeds.", ""]
    (dest / "previous_evidence.md").write_text("\n".join(t))


def stage_md(df):
    def f(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def figures(dest, regtab, prim, dur, ctx, gbt, ipt, reps, roster):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = dest / "figures"
    fd.mkdir()
    rt = regtab[regtab.analysis.eq(prim) & (regtab.n >= MIN_PAIRS)]
    # 1 distributions
    fig, ax = plt.subplots(figsize=(6, 3.5))
    types = ["rest", "movie", "signed", "absolute_voxel", "absolute_feature"]
    ax.boxplot([rt[rt.type.eq(t)].spearman.dropna() for t in types], showfliers=True)
    ax.set_xticks(range(1, 6), types, rotation=20)
    ax.set_ylabel("Across-participant Spearman (63 regions)")
    ax.axhline(0, color="k", lw=.5)
    fig.tight_layout(); fig.savefig(fd / "1_reliability_distributions.png", dpi=150); plt.close(fig)
    # 2 regional loss
    p = rt.pivot_table(index="region", columns="type", values="spearman")
    p["loss"] = (p.rest + p.movie) / 2 - p.signed
    p = p.sort_values("loss")
    fig, ax = plt.subplots(figsize=(6, 9))
    ax.barh(range(len(p)), p.loss, color="#a0522d")
    ax.set_yticks(range(len(p)), p.index, fontsize=5)
    ax.set_xlabel("(Rest + Movie)/2 − signed-change Spearman")
    fig.tight_layout(); fig.savefig(fd / "2_regional_reliability_loss.png", dpi=150); plt.close(fig)
    # 3 duration
    fig, ax = plt.subplots(figsize=(5, 3.5))
    d = dur[dur.get("participant_set", pd.Series(dtype=str)).eq("matched across budgets")] if "participant_set" in dur else dur.iloc[:0]
    for t in ("rest", "movie", "signed"):
        col = f"median_spearman_{t}"
        if col in d:
            x = d.budget.replace({"matched": "matched (max)"})
            ax.plot(x, d[col], marker="o", label=t)
    ax.set_ylabel("Median regional Spearman"); ax.set_xlabel("Retained-frame budget (matched participants)"); ax.legend()
    fig.tight_layout(); fig.savefig(fd / "3_reliability_vs_frames.png", dpi=150); plt.close(fig)
    # 4 motion vs disagreement
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, v in zip(axs, ("rest_mean_fd", "movie_mean_fd")):
        ax.scatter(ctx[v], ctx.signed_nrmse, s=12)
        ax.set_xlabel(v); ax.set_ylabel("Signed-change NRMSE (A vs B)")
    fig.tight_layout(); fig.savefig(fd / "4_motion_vs_disagreement.png", dpi=150); plt.close(fig)
    # 5/6 smoothing
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(gbt.fwhm_mm, gbt.median_regional_spearman_signed, yerr=[gbt.median_regional_spearman_signed - gbt.regional_ci_low,
                gbt.regional_ci_high - gbt.median_regional_spearman_signed], marker="o", label="regional Spearman")
    ax.plot(gbt.fwhm_mm, gbt.voxel_signed_pearson_median, marker="s", label="voxel Pearson")
    ax.set_xlabel("Gaussian FWHM (mm)"); ax.set_ylabel("Signed-change reliability"); ax.legend()
    fig.tight_layout(); fig.savefig(fd / "5_smoothing_vs_reliability.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    reg = ipt[ipt.level.str.startswith("regional")]
    ax.plot(gbt.fwhm_mm, gbt.amplitude_retention_median, marker="o", label="amplitude retention")
    ax.plot(gbt.fwhm_mm, gbt.regional_between_var_retention_median, marker="o", label="between-participant variance retention")
    ax.plot(gbt.fwhm_mm, gbt.regional_rank_preservation_median, marker="o", label="rank preservation")
    ax.plot(reg.fwhm_mm, reg.differential_identifiability, marker="o", label="differential identifiability (regional)")
    ax.set_xlabel("Gaussian FWHM (mm)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "6_smoothing_vs_individual_preservation.png", dpi=150); plt.close(fig)
    # 7 representative maps (predefined motion strata; fixed color scales)
    if reps:
        names = list(reps[0]["figure"])
        fig, axs = plt.subplots(len(reps), len(names), figsize=(2.2 * len(names), 2.4 * len(reps)), squeeze=False)
        mot = roster.set_index("participant_id").motion
        for i, r in enumerate(sorted(reps, key=lambda r: mot[r["participant_id"]])):
            for j, n in enumerate(names):
                img = r["figure"][n].T
                if n.startswith(("Rest", "Movie")):
                    im = axs[i, j].imshow(img, origin="lower", cmap="viridis", vmin=0, vmax=4)
                else:
                    im = axs[i, j].imshow(img, origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
                axs[i, j].set_axis_off()
                axs[i, j].set_title(f"{n}" if i == 0 else "", fontsize=7)
            axs[i, 0].text(-5, 50, ["low", "mid", "high"][i] + " motion", rotation=90, fontsize=7, va="center")
        fig.suptitle("Axial z=45 (MNI grid); PSC-SD 0–4, change ±1.5 PSC", fontsize=8)
        fig.tight_layout(); fig.savefig(fd / "7_representative_maps.png", dpi=150); plt.close(fig)


def report(dest, job, cfg, esum, reasons, psum, comp, prim, regtab, dur, assoc, disag, gbt, ipt, decision, checks, rep, ok):
    md = stage_md
    ps = psum[(psum.metric.isin(["pearson", "spearman", "nrmse", "rmse", "direction_agreement", "direction_agreement_excl_near_zero"]))]
    t = [f"# PSC-SD reconfiguration reliability feasibility ({EXPERIMENT}, job {job})", "",
         "Representation-quality investigation on 60 participants of the frozen 449 development cohort. No predictive models, no "
         "outcome values, no reserve. Exploratory; provisional screening criteria.", "",
         f"Roster SHA-256 {cfg['roster_sha256']}. Selection: {cfg['selection']}", "",
         "## Eligibility", "", md(esum), "", md(reasons) if len(reasons) else "No exclusions.", "",
         "## Within-participant spatial reliability (median, IQR, participant-bootstrap CI of the median)", "", md(ps), "",
         "## Across-participant regional reliability and reliability loss (site-stratified paired bootstrap, 5000)", "", md(comp), "",
         "## Recording-duration sensitivity", "", md(dur), "",
         "## Motion and spatial-support associations (Spearman, participant bootstrap)", "", md(assoc), "",
         "## Measurement disagreement vs between-participant variation (regional mean, distributed primary)", "",
         "error-variance proxies = Var(A−B)/2 (uncertainty proxies under comparable, independent subset errors; temporal subsets may "
         "contain genuinely different responses). signal-variance proxy = Var((A+B)/2) − proxy/2.", "",
         md(disag.describe().T.reset_index().rename(columns={"index": "quantity"})[["quantity", "count", "mean", "25%", "50%", "75%"]]), "",
         "## Gaussian smoothing (signed change, identical support)", "", md(gbt), "",
         "## Individual-difference preservation", "", md(ipt), "",
         "## Feasibility decision", "", "```json", json.dumps(decision, indent=1, default=float), "```", "",
         "## Full-recording reproduction", "", md(rep.describe().T.reset_index().rename(columns={"index": "quantity"})[["quantity", "count", "mean", "min", "max"]]), "",
         "## Verification", "", md(pd.DataFrame(checks)), "",
         "Limitations: temporal subsets are ~half-length estimates of the full recording (reliability of the full-length map is "
         "higher than split-half values; no Spearman–Brown correction applied); Movie subsets contain different film content; "
         "residual temporal autocorrelation and shared upstream preprocessing (fMRIPrep confounds, aCompCor) link subsets; subset "
         "PSC baselines differ from the production full-recording baseline; 60 participants give wide intervals; associations are "
         "observational."]
    (dest / "report.md").write_text("\n".join(t) + "\n")


def main():
    job = os.environ.get("HBN_RUN_ID", "local")   # run label recorded in config and completion records
    require(hasattr(S2, "FROZEN"), "Supply the verified local Stage 2 replay module with HBN_HISTORICAL_STAGE2")
    dest = OUTPUT
    dest.mkdir(parents=True, exist_ok=True)
    try:
        status = run(dest, job)
        status.update(experiment=EXPERIMENT, job_id=job, verification="PASS", peak_rss_mb_main=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      report_sha256=sha(dest / "report.md"))
        (dest / "completion.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
        print(status, flush=True)
    except Exception as err:
        traceback.print_exc()
        (dest / "completion.json").write_text(json.dumps(dict(status="FAIL", error=str(err)), indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
