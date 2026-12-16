#!/usr/bin/env python3
"""Multiscale clinical information preservation — externalizing prediction from Movie PSC-SD (multiscale_exp).

Post-Stage-7B exploratory development-cohort extension with an analysis plan fixed before execution
(config/analysis_plan.json). Frozen 449-person development cohort, frozen historical 5 outer x 4 inner folds,
continuous externalizing outcome only, Movie PSC-SD only.

Representations (Stage 5B implementation, imported unmodified): G0, G0m, G4, G8, G12, D8.
Primary family: 63-region Harvard-Oxford mean/RMS -> median imputation -> scaling -> PCA(8) -> score
standardization -> Ridge (historical K_O2 pipeline, re-expressed from retained code and reproduced first).
Secondary family: Stage 5A direct voxel PCA (64 components) -> score standardization -> Ridge.
Demographic baselines (training mean, age, sex, age+sex) and imaging + age/sex additive fusion.
Primary endpoint: anatomical imaging-only delta MSE G12 - G0m, 20,000 site-stratified bootstrap replicates.

No reserve participants, outcomes, images or benchmark subset lists are read. No Rest maps are opened. No
permanent participant-level images are written. Historical outputs are checksummed before and after.
"""
import gzip
import hashlib
import io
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

import numpy as np
import pandas as pd

T0 = time.time()
SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_ANALYSIS = SCRIPT_DIR.parents[1]
ROOT = Path(os.getenv("ROOT", SCRIPT_DIR.parents[3])).resolve()
EXPERIMENT = os.getenv("EXPERIMENT_NAME", "multiscale_exp")
SMOKE = int(os.getenv("SMOKE", "0"))
JOB = os.getenv("SLURM_JOB_ID", "interactive")
DEST = Path(os.environ["DEST"]) if os.getenv("DEST") else None
WORKERS = int(os.getenv("SLURM_CPUS_PER_TASK", "4"))

BASE = ROOT / "models/multiscale_clinical"
PLAN_FILE = SCRIPT_DIR.parent / "config/multiscale_externalizing.json"
MSI_ROOT = ROOT / "analysis/multiscale_information_preservation"
RET = Path(os.environ.get("HBN_RETAINED_RESULTS", ROOT / "models/retained_validation_results"))
KO2 = RET / "externalizing/movie_pscsd_standardized_pca"
ADAPTER = ROOT / "models/cnn_isc/config/development_manifest.json"
PHENOTYPE = ROOT / "data/HBN_BIDS/study-HBN_desc-participants.tsv"
COHORT_TSV = MSI_ROOT / "config/development_cohort_449.tsv"
FOLDS_TSV = MSI_ROOT / "config/development_folds_449.tsv"
COHORTS_JSON = MSI_ROOT / "config/cohorts.json"
HIST_FEATURES = ROOT / "scripts/preprocessing/stage_3/emotion_aware/results/emotion_production_v01/8855623/anatomical_features.tsv"
PROD = ROOT / "processed/variability_sd"
S7B = MSI_ROOT / "stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801"
S7B_SUMMARY = S7B / "final_representation_summary.tsv"
LOCKED = MSI_ROOT / "stage_7_integrated_evaluation/results/locked_benchmark_v01/10188138"

EXPECTED = dict(
    roster="d86a97db2db0324355a2df68dd704cf525d548c43cb903dc3e9b9942ed7ec800",
    adapter="8672dd12ce9e5c936716a1b9934cfb7c160359483b73f2bca3671b1e6d4e1c2e",
    folds_tsv="88f9572fca618401a71f1455dbddf3eee0757bfe3f67fec325b8f0686df9b4bb",
    hist_features="dbb42466f0002cedc588683a163c2633e3f4d11f4069c5cbe4d7d64aa306deb9",
    ko2_predictions="a6de66c0af5d30136d269b92ec0f7502d716bc0307d6e2a9e01bf453dc7bb250",
    ko2_config="9ee8425b95227be8faf360b7e622e51f460b17d45778255d70511eb7c8294a5c",
    s7b_summary="1b4e3aabead2b603b2e7d6190f17edcd8b3ee19631ce19cbb24212a383c2e07f",
    s7b_report="8a8c4cb0d3cfdda68dbae842d536b82c8b397ed645141bb55d6502d5065c34f6",
)

sys.path.insert(0, str(SOURCE_ANALYSIS / "shared"))
sys.path.insert(0, str(SOURCE_ANALYSIS / "stage_5_condition_information/scripts"))
sys.path.insert(0, str(SOURCE_ANALYSIS / "stage_2_reliability/scripts"))
sys.path.insert(0, str(SCRIPT_DIR / "replay_support"))
import atlas_indexing as ai  # noqa: E402  (verified shared atlas helper)
import condition_information as ci  # noqa: E402  (Stage 5A: voxel_pca, std_scores, boot_counts, load_nii)
import multiscale_condition_information as msi  # noqa: E402  (Stage 5B: FWHMS, DOWN, derive)
import reconfiguration_feasibility as feas  # noqa: E402  (Stage 2A mask-aware Gaussian smooth())
import emotion_regression as prior  # noqa: E402  (historical K_O2 standardize/project/metrics/read_fields)
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PLAN = json.loads(PLAN_FILE.read_text())
REPS = PLAN["representations"]
ALPHAS = tuple(PLAN["ridge_alphas"])
PER_BLOCK = 8
VOX_K = PLAN["voxel_family"]["components"]
B = 500 if SMOKE else PLAN["primary_endpoint"]["bootstrap"]["replicates"]
BOOT_SEED = PLAN["primary_endpoint"]["bootstrap"]["seed"]
TOL = PLAN["reproduction_tolerance"]
SHAPE = ai.SHAPE
S8, PREF8 = msi.DOWN["D8"]
SHAPE_D8 = tuple(len(range(0, n, S8)) for n in SHAPE)
D8_MIN_PTS = PLAN["anatomical_family"]["d8_region_eligibility"]["min_valid_points"]
D8_MIN_COV = PLAN["anatomical_family"]["d8_region_eligibility"]["min_lattice_coverage"]
NATIVE_MIN = PLAN["anatomical_family"]["native_min_support_voxels"]
FAMILY_OF = {"G0": "original", "G0m": "original", "G4": "Gaussian", "G8": "Gaussian", "G12": "Gaussian",
             "D8": "downsampled"}
COL = {"original": "#5f5f5f", "Gaussian": "#257de0", "downsampled": "#f47230"}  # Stage 7B colours
OPENED = []          # every input file opened by the main process (audit of reserve / Rest non-access)
CHECKS = []
warnings.filterwarnings("ignore", message="Mean of empty slice")


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def sha(p):
    return ci.sha(p)


def opened(p, kind):
    OPENED.append(dict(path=str(p), kind=kind))
    return p


def check(area, name, ok, value="", stop=False):
    CHECKS.append(dict(area=area, check=name, status="PASS" if ok else "FAIL", value=str(value)))
    log("CHECK", "PASS" if ok else "FAIL", area, "|", name, "|", value)
    if stop and not ok:
        raise RuntimeError(f"STOP: required check failed: {area} / {name} ({value})")


# ============================================================================ cohort, folds, outcome
def drop_other_targets(pairs):
    """JSON hook: discard every non-externalizing clinical target key as soon as its object is decoded."""
    return {k: v for k, v in pairs if k not in ("internalizing", "p_factor")}


def load_cohort():
    cj = json.loads(opened(COHORTS_JSON, "config").read_text())["development_449"]
    roster = pd.read_csv(opened(COHORT_TSV, "config"), sep="\t", dtype=str)
    ids = sorted(roster.participant_id)
    check("cohort", "449 unique development participants", len(ids) == 449 == len(set(ids)), len(ids), stop=True)
    check("cohort", "site composition RU 266 / CBIC 183",
          roster.site.value_counts().to_dict() == {"HBNsiteRU": 266, "HBNsiteCBIC": 183},
          roster.site.value_counts().to_dict(), stop=True)
    key = prior.roster_key(ids)
    ko2cfg = json.loads(opened(KO2 / "config.json", "historical").read_text())
    check("cohort", "roster SHA-256 = cohorts.json = K_O2 config = plan",
          key == cj["roster_sha256"] == ko2cfg["roster_sha256"] == PLAN["cohort"]["roster_sha256"]
          == EXPECTED["roster"], key, stop=True)
    site = dict(zip(roster.participant_id, roster.site))
    # Development adapter: identifiers, frozen folds and the externalizing target only.
    check("folds", "development adapter SHA-256", sha(opened(ADAPTER, "adapter")) == EXPECTED["adapter"]
          == cj["folds"]["source_sha256"], EXPECTED["adapter"][:16], stop=True)
    doc = json.loads(ADAPTER.read_bytes(), object_pairs_hook=drop_other_targets)
    check("outcome", "only the externalizing target is retained from the adapter",
          doc["target_columns"] == {"externalizing": PLAN["outcome"]["column"]}
          and all(set(p) == {"externalizing", "id", "isc", "mask", "movie", "rest"} for p in doc["participants"])
          and set(doc["eligible"]) == {"externalizing"}, doc["target_columns"], stop=True)
    people = {p["id"]: p for p in doc["participants"]}
    check("cohort", "adapter IDs = roster", sorted(people) == ids, len(people), stop=True)
    check("outcome", "externalizing available for all 449 (no unexpected missingness)",
          set(doc["eligible"]["externalizing"]) == set(ids)
          and all(np.isfinite(float(people[p]["externalizing"])) for p in ids), "449/449", stop=True)
    y_all = {p: float(people[p]["externalizing"]) for p in ids}
    # Frozen folds from the adapter, cross-checked against the frozen fold TSV and the K_O2 predictions.
    check("folds", "fold TSV SHA-256", sha(opened(FOLDS_TSV, "config")) == EXPECTED["folds_tsv"]
          == cj["folds"]["file_sha256"], EXPECTED["folds_tsv"][:16], stop=True)
    ft = pd.read_csv(FOLDS_TSV, sep="\t", dtype={"participant_id": str})
    outer = doc["outer"]
    ok = len(outer) == 5 and all(len(f["inner"]) == 4 for f in outer)
    rows = []
    for k, f in enumerate(outer, 1):
        ok &= sorted(f["train"]) == f["train"] and sorted(f["val"]) == f["val"]
        ok &= set(f["train"]) | set(f["val"]) == set(ids) and not set(f["train"]) & set(f["val"])
        g = ft[ft.outer_fold == k]
        ok &= set(g.participant_id[g.role_in_outer == "test"]) == set(f["val"])
        ok &= set(g.participant_id[g.role_in_outer == "train"]) == set(f["train"])
        for j, inn in enumerate(f["inner"], 1):
            ok &= set(inn["train"]) | set(inn["val"]) == set(f["train"]) and not set(inn["train"]) & set(inn["val"])
            ok &= set(g.participant_id[(g.role_in_outer == "train") & (g.inner_validation_fold == j)]) == set(inn["val"])
        for p in f["val"]:
            rows.append(dict(participant_id=p, site=site[p], outer_fold=k, role="test", inner_validation_fold=0))
        for j, inn in enumerate(f["inner"], 1):
            for p in inn["val"]:
                rows.append(dict(participant_id=p, site=site[p], outer_fold=k, role="train", inner_validation_fold=j))
    fold_manifest = pd.DataFrame(rows).sort_values(["outer_fold", "participant_id"]).reset_index(drop=True)
    sizes = [len(f["val"]) for f in outer]
    check("folds", "5 outer x 4 inner; adapter folds = frozen fold TSV; outer sizes 92/89/92/88/88",
          ok and sizes == [92, 89, 92, 88, 88] and len(fold_manifest) == 449 * 5, sizes, stop=True)
    ref = pd.read_csv(opened(KO2 / "predictions.tsv", "historical"), sep="\t", float_precision="round_trip",
                      dtype={"participant_id": str})
    check("reproduction", "K_O2 predictions file SHA-256", sha(KO2 / "predictions.tsv") == EXPECTED["ko2_predictions"],
          EXPECTED["ko2_predictions"][:16], stop=True)
    outer_of = {p: k for k, f in enumerate(outer, 1) for p in f["val"]}
    check("folds", "K_O2 outer-fold assignment identical",
          all(outer_of[r.participant_id] == r.outer_fold for r in ref.itertuples()) and len(ref) == 449, "449", stop=True)
    check("outcome", "adapter externalizing = K_O2 observed values (exact)",
          all(y_all[r.participant_id] == r.observed for r in ref.itertuples()), "exact", stop=True)
    # Demographics: column-restricted read of age and sex only.
    ph = prior.read_fields(opened(PHENOTYPE, "phenotype(age,sex only)"), "\t", ["age", "sex"], set(ids))
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan
    miss = [p for p in ids if p not in ph or ph[p][1] not in ("Female", "Male") or not np.isfinite(num(ph[p][0]))]
    check("demographics", "age and sex recorded for all 449", not miss, f"missing {len(miss)}", stop=True)
    age = {p: float(ph[p][0]) for p in ids}
    sex = {p: float(ph[p][1] == "Male") for p in ids}
    check("demographics", "historical sex coding counts Male 274 / Female 175",
          sum(sex.values()) == 274 and len(ids) - sum(sex.values()) == 175, int(sum(sex.values())), stop=True)
    return dict(ids=ids, site=site, y=y_all, age=age, sex=sex, outer=outer, fold_manifest=fold_manifest,
                ko2_ref=ref, ko2cfg=ko2cfg, cohort_json=cj)


def make_splits(ids, outer):
    """Index splits restricted to ``ids`` (sorted), preserving the frozen adapter lists (historical splits())."""
    pos = {p: i for i, p in enumerate(ids)}
    keep = set(ids)

    def r(s):
        tr = np.asarray([pos[p] for p in s["train"] if p in keep])
        va = np.asarray([pos[p] for p in s["val"] if p in keep])
        if len(tr) == 0 or len(va) == 0:
            raise RuntimeError("empty partition after restriction")
        return tr, va
    out = []
    for f in outer:
        tr, va = r(f)
        out.append((tr, va, [r(s) for s in f["inner"]]))
    return out


# ============================================================================ modelling
_cache = {}


def ridge_all(X, Z, ytr):
    return np.column_stack([Ridge(alpha=a).fit(X, ytr).predict(Z) for a in ALPHAS])


def nested(design, y, splits, n):
    """Pooled inner squared-error alpha selection (earliest alpha on exact ties), refit on outer training."""
    pred = np.full(n, np.nan)
    sel, infos = [], []
    for k, (tr, va, inner) in enumerate(splits, 1):
        losses = np.zeros(len(ALPHAS))
        for a, b in inner:
            X, Z, _ = design(a, b)
            losses += ((ridge_all(X, Z, y[a]) - y[b, None]) ** 2).sum(0)
        j = int(np.argmin(losses))
        X, Z, info = design(tr, va)
        pred[va] = Ridge(alpha=ALPHAS[j]).fit(X, y[tr]).predict(Z)
        npool = sum(len(b) for _, b in inner)
        sel.append(dict(outer_fold=k, alpha=ALPHAS[j], alpha_index=j, inner_pooled_mse=losses[j] / npool,
                        exact_tie=int(np.sum(losses == losses[j]) > 1), eligible_candidates=len(ALPHAS),
                        **{f"inner_mse_alpha_{a:g}": losses[i] / npool for i, a in enumerate(ALPHAS)}))
        infos.append(dict(outer_fold=k, **info))
    return pred, sel, infos


def anat_design(F, name):
    """Historical K_O2 separate_block: median impute + scale, full-SVD PCA(8), training score standardization."""
    def design(tr, te):
        key = ("anat", name, tr.tobytes(), te.tobytes())
        if key not in _cache:
            a, b = F[tr], F[te]
            info = dict(input_features=F.shape[1], train_missing_fraction=float(np.isnan(a).mean()),
                        test_missing_fraction=float(np.isnan(b).mean()),
                        all_missing_training_columns=int(np.isnan(a).all(0).sum()))
            a, b = prior.standardize(a, b)
            x, z, rank = prior.project(a, b, PER_BLOCK)
            if rank < PER_BLOCK or x.shape[1] != PER_BLOCK:
                raise RuntimeError(f"{name}: rank {rank} below {PER_BLOCK}")
            sc = StandardScaler().fit(x)
            info.update(pca_components=PER_BLOCK, rank=rank)
            _cache[key] = (sc.transform(x), sc.transform(z), info)
        return _cache[key]
    return design


def voxel_design(X, VP, name, smoke):
    """Stage 5A voxel_pca (>=95% training eligibility, training-mean imputation, centering, eigh PCA) + std_scores."""
    def design(tr, te):
        key = ("vox", name, tr.tobytes(), te.tobytes())
        if key not in _cache:
            Str, Ste, info = ci.voxel_pca(X, VP, dict(tr=tr), tr, te, None, None, VOX_K)
            if info["components"] != VOX_K and not smoke:
                raise RuntimeError(f"{name}: voxel PCA rank {info['components']} below {VOX_K}")
            a, b = ci.std_scores(Str, Ste)
            out = dict(input_features=int(X.shape[1]), retained_features=info["support_voxels"],
                       train_missing_fraction=info["train_missing_fraction"],
                       test_missing_fraction=info["test_missing_fraction"], pca_components=info["components"],
                       explained_variance_total=float(np.sum(info["explained_variance_ratio"])))
            _cache[key] = (a, b, out)
        return _cache[key]
    return design


def demo_design(D, name):
    def design(tr, te):
        a, b = prior.standardize(D[tr], D[te])
        return a, b, dict(input_features=D.shape[1], pca_components=0, train_missing_fraction=float(np.isnan(D[tr]).mean()))
    return design


def fusion_design(img, D):
    def design(tr, te):
        x, z, info = img(tr, te)
        c, d = prior.standardize(D[tr], D[te])
        return np.hstack([x, c]), np.hstack([z, d]), dict(info, demographic_columns=D.shape[1])
    return design


def mean_baseline(y, splits, n):
    pred = np.full(n, np.nan)
    for tr, va, _ in splits:
        pred[va] = y[tr].mean()
    return pred


# ============================================================================ image processing (workers)
_W = {}


def derive_movie(vol, mask):
    """Stage 5B derive() restricted to the Movie map (identical arithmetic; verified against msi.derive)."""
    v64 = vol.astype(np.float64)
    G, valid = {}, {}
    for g, h in msi.FWHMS.items():
        G[g], valid[g] = feas.smooth(v64, mask, h)
    C = mask.copy()
    for va in valid.values():
        C &= va
    rep = {"G0": np.where(mask, v64, np.nan), "G0m": np.where(C, v64, np.nan)}
    for g in ("G4", "G8", "G12"):
        rep[g] = np.where(C, G[g], np.nan)
    Cs = C[::S8, ::S8, ::S8]
    rep["D8"] = np.where(Cs, G[PREF8][::S8, ::S8, ::S8], np.nan)
    return rep, C, valid


def regional(flat, rows_idx, d8_lattice=None):
    """Region-major [mean, RMS] over finite values of each region (historical K_O2 order and arithmetic)."""
    out = np.full(126, np.nan)
    cnt = np.zeros(63, np.int64)
    for r, idx in enumerate(rows_idx):
        v = flat[idx]
        v = v[np.isfinite(v)]
        cnt[r] = v.size
        ok = v.size >= NATIVE_MIN if d8_lattice is None else (
            v.size >= D8_MIN_PTS and v.size >= D8_MIN_COV * d8_lattice[r])
        if ok:
            out[2 * r] = float(v.mean())
            out[2 * r + 1] = float(np.sqrt(np.mean(v * v)))
    return out, cnt


def w_mask(args):
    pid, exp_sha = args
    img, h = ci.load_nii(PROD / pid / "shared_mask.nii.gz")
    m = np.asarray(img.dataobj) > 0
    return pid, h == exp_sha, np.flatnonzero(m.ravel()).astype(np.int32)


def w_process(args):
    i, pid, exp = args
    try:
        mimg, hm = ci.load_nii(PROD / pid / "shared_mask.nii.gz")
        img, hv = ci.load_nii(PROD / pid / "movie_sd.nii.gz")
        aff = _W["affine"]
        flags = dict(sha_mask=hm == exp["shared_mask.nii.gz"], sha_movie=hv == exp["movie_sd.nii.gz"],
                     geometry=bool(mimg.shape == SHAPE and img.shape == SHAPE
                                   and np.allclose(mimg.affine, aff, atol=1e-4) and np.allclose(img.affine, aff, atol=1e-4)
                                   and np.allclose(img.header.get_zooms()[:3], 2.0)))
        mask = np.asarray(mimg.dataobj) > 0
        vol = np.asarray(img.dataobj, dtype=np.float32)
        flags["movie_finite_positive_in_mask"] = bool(np.all(np.isfinite(vol[mask])) and np.all(vol[mask] > 0))
        flags["movie_zero_outside_mask"] = bool(np.all(vol[~mask] == 0))
        rep, C, valid = derive_movie(vol, mask)
        flags["d8_shape"] = rep["D8"].shape == SHAPE_D8
        flags["d8_equals_g12_at_sampled_coordinates"] = bool(np.array_equal(rep["D8"], rep["G12"][::S8, ::S8, ::S8],
                                                                            equal_nan=True))
        flags["d8_support_equals_sampled_common_support"] = bool(np.array_equal(np.isfinite(rep["D8"]), C[::S8, ::S8, ::S8]))
        flags["common_support_policy"] = bool(np.array_equal(C, mask & np.logical_and.reduce(list(valid.values())))
                                              and set(valid) == {"G2", "G4", "G6", "G8", "G9", "G12"})
        if i < _W["n_verify"]:
            ref, Cr, _, _ = msi.derive(vol, vol, mask)
            flags["stage5b_derive_identical"] = bool(np.array_equal(Cr, C) and all(
                np.array_equal(ref[r][1], rep[r], equal_nan=True) for r in REPS))
        feats, counts = {}, {}
        for r in REPS:
            flat = rep[r].ravel()  # C order: atlas rows are C-order flat indices
            if r == "D8":
                feats[r], counts[r] = regional(flat, _W["ridx_d8"], _W["lat_d8"])
            else:
                feats[r], counts[r] = regional(flat, _W["ridx"])
        mi, Ci = np.flatnonzero(mask.ravel()), np.flatnonzero(C.ravel())
        vals = {"G0": rep["G0"].ravel()[mi].astype(np.float32)}
        for r in ("G0m", "G4", "G8", "G12"):
            vals[r] = rep[r].ravel()[Ci].astype(np.float32)
        vals["D8"] = rep["D8"].ravel().astype(np.float32)
        return dict(i=i, pid=pid, flags=flags, mask_idx=mi.astype(np.int32), C_idx=Ci.astype(np.int32), vals=vals,
                    feats=feats, counts=counts, n_mask=int(mask.sum()), n_common=int(C.sum()),
                    n_valid={g: int(v.sum()) for g, v in valid.items()}, n_d8=int(np.isfinite(rep["D8"]).sum()),
                    n_d8_lattice_mask=int(mask[::S8, ::S8, ::S8].sum()))
    except Exception:
        return dict(i=i, pid=pid, error=traceback.format_exc())


# ============================================================================ statistics
def metrics(y, p):
    return prior.metrics(y, p)


def boot_ci(stat_b, alpha):
    return (float(np.quantile(stat_b, alpha / 2, method="linear")),
            float(np.quantile(stat_b, 1 - alpha / 2, method="linear")))


def contrast(name, a, b, e2, y, Cm, family, kind, m=None):
    d = e2[a] - e2[b]
    S = Cm.sum(1).astype(float)
    db = Cm @ d / S
    vb = Cm @ (y * y) / S - (Cm @ y / S) ** 2
    lo, hi = boot_ci(db, 0.05)
    r2b = -db / vb
    rlo, rhi = boot_ci(r2b, 0.05)
    row = dict(contrast=name, family=family, kind=kind, config_a=a, config_b=b, n=len(d),
               mse_a=float(e2[a].mean()), mse_b=float(e2[b].mean()), delta_mse=float(d.mean()),
               ci95_low=lo, ci95_high=hi, delta_r2=float(-d.mean() / y.var()), delta_r2_ci95_low=rlo,
               delta_r2_ci95_high=rhi, bootstrap_replicates=Cm.shape[0], bootstrap_seed=BOOT_SEED,
               bootstrap_sd=float(db.std(ddof=1)), proportion_replicates_below_zero=float(np.mean(db < 0)),
               status=("not established (95% CI includes 0)" if lo <= 0 <= hi else
                       (f"{a} lower MSE (95% CI excludes 0)" if hi < 0 else f"{b} lower MSE (95% CI excludes 0)")))
    if m:
        alo, ahi = boot_ci(db, 0.05 / m)
        row.update(adjustment=f"Bonferroni m={m} (exploratory)", adj_ci_low=alo, adj_ci_high=ahi,
                   adj_status="not established" if alo <= 0 <= ahi else "excludes 0")
    return row, db


def r2_boot(y, p, Cm):
    S = Cm.sum(1).astype(float)
    mse = Cm @ ((y - p) ** 2) / S
    var = Cm @ (y * y) / S - (Cm @ y / S) ** 2
    return 1 - mse / var


# ============================================================================ main
def main():
    global DEST
    smoke = bool(SMOKE)
    if DEST is None:
        DEST = BASE / "results/externalizing/movie_pscsd" / (EXPERIMENT + ("_smoke" if smoke else "")) / JOB
    DEST.mkdir(parents=True, exist_ok=True)
    log(f"multiscale_externalizing job={JOB} smoke={SMOKE} workers={WORKERS} dest={DEST}")
    code_sha = sha(Path(__file__))
    plan_sha = sha(PLAN_FILE)
    lib = {n: sha(Path(m.__file__)) for n, m in (("atlas_indexing", ai), ("condition_information", ci),
                                                 ("multiscale_condition_information", msi),
                                                 ("reconfiguration_feasibility", feas), ("emotion_regression", prior))}
    protected = [KO2 / f for f in sorted(os.listdir(KO2))] + [RET / "scripts" / f for f in sorted(os.listdir(RET / "scripts"))
                                                            if f.endswith(".py")]
    protected += [S7B / "report.md", S7B / "completion.json", S7B_SUMMARY, LOCKED / "report.md", LOCKED / "completion.json",
                  HIST_FEATURES, ai.ATLAS, ai.PLAN, ADAPTER, COHORT_TSV, FOLDS_TSV, COHORTS_JSON,
                  Path(ci.__file__), Path(msi.__file__), Path(feas.__file__), Path(ai.__file__)]
    prot_before = {str(p): sha(p) for p in protected}
    check("protection", "Stage 7B summary / report checksums", prot_before[str(S7B_SUMMARY)] == EXPECTED["s7b_summary"]
          and prot_before[str(S7B / "report.md")] == EXPECTED["s7b_report"], "match", stop=True)
    config = dict(experiment=EXPERIMENT, job=JOB, smoke=SMOKE, root=str(ROOT), dest=str(DEST), plan=PLAN,
                  plan_file=str(PLAN_FILE), plan_sha256=plan_sha, implementation=str(Path(__file__)),
                  implementation_sha256=code_sha, imported_modules_sha256=lib, ridge_alphas=ALPHAS,
                  anatomical_components=PER_BLOCK, voxel_components=VOX_K, bootstrap_replicates=B,
                  bootstrap_seed=BOOT_SEED, d8_shape=SHAPE_D8, workers=WORKERS,
                  environment=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                                   sklearn=__import__("sklearn").__version__, scipy=__import__("scipy").__version__,
                                   threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                                      "OMP_NUM_THREADS")}))
    ci.atomic_json(DEST / "config.json", config)

    # ---------------------------------------------------------------- atlas orientation
    res = ai.self_test()
    check("atlas", "atlas_indexing.self_test (incl. deliberately wrong order detected)", all(ok for _, ok, _ in res),
          f"{sum(ok for _, ok, _ in res)}/{len(res)}", stop=True)
    atlas, labels, affine, plan = ai.load_atlas(verify=True)
    check("atlas", "frozen atlas checksum, 63 regions, C-order rows", atlas.shape == (63, int(np.prod(SHAPE))),
          atlas.shape, stop=True)
    ridx = ai.region_indices(atlas, "C")
    vol_atlas = ai.atlas_volume(atlas)
    samp = vol_atlas[:, ::S8, ::S8, ::S8]
    rows_d8 = samp.reshape(63, -1)  # C order on the D8 lattice
    ridx_d8 = [np.flatnonzero(r) for r in rows_d8]
    lat_d8 = rows_d8.sum(1).astype(float)
    aff_d8 = affine @ np.diag([S8, S8, S8, 1.0])
    lat_ijk = np.array(np.unravel_index(np.arange(int(np.prod(SHAPE_D8))), SHAPE_D8, order="C"))
    nat_flat = np.ravel_multi_index(tuple(lat_ijk * S8), SHAPE, order="C")
    world_d8 = (aff_d8[:3, :3] @ lat_ijk + aff_d8[:3, 3:4]).T
    world_nat = ai.world_mm(nat_flat, "C", affine)
    phys = np.allclose(world_d8, world_nat) and np.array_equal(rows_d8, atlas[:, nat_flat])
    check("D8", f"D8 shape {SHAPE_D8}, affine = native affine x diag(4,4,4,1), origin voxel (0,0,0)",
          SHAPE_D8 == (23, 28, 23) and np.allclose(aff_d8[:3, 3], affine[:3, 3]) and np.allclose(np.diag(aff_d8)[:3],
                                                                                              np.diag(affine)[:3] * S8),
          aff_d8.tolist(), stop=True)
    check("D8", "sampled atlas rows = atlas labels at physically corresponding native voxels (world mm)", phys,
          f"{int(lat_d8.sum())} region-lattice points", stop=True)
    wrong_d8 = atlas.reshape((63,) + SHAPE, order="F")[:, ::S8, ::S8, ::S8].reshape(63, -1)
    check("D8", "Fortran-order (incorrect) D8 atlas sampling would differ (detected)",
          not np.array_equal(wrong_d8, rows_d8), "differs")

    # ---------------------------------------------------------------- cohort, folds, outcome, demographics
    C0 = load_cohort()
    ids_all = C0["ids"]
    y449 = np.array([C0["y"][p] for p in ids_all])
    splits449 = make_splits(ids_all, C0["outer"])

    # ---------------------------------------------------------------- historical reproduction (file features)
    hf = pd.read_csv(opened(HIST_FEATURES, "historical_features"), sep="\t", float_precision="round_trip",
                     usecols=["participant_id", "representation", "parcel_index", "parcel", "voxel_count",
                              "spatial_mean", "spatial_rms"])
    check("reproduction", "historical anatomical_features.tsv SHA-256", sha(HIST_FEATURES) == EXPECTED["hist_features"],
          EXPECTED["hist_features"][:16], stop=True)
    hf = hf[hf.representation == "movie_psc_sd"].sort_values(["participant_id", "parcel_index"])
    check("reproduction", "historical Movie PSC-SD rows: 449 x 63, frozen label order",
          len(hf) == 449 * 63 and sorted(set(hf.participant_id)) == ids_all
          and hf.parcel.tolist()[:63] == labels and plan["atlas_labels"] == labels, len(hf), stop=True)
    FH = hf[["spatial_mean", "spatial_rms"]].to_numpy().reshape(449, 126)
    CH = hf.voxel_count.to_numpy().reshape(449, 63)
    ref = C0["ko2_ref"].set_index("participant_id").loc[ids_all]
    pred_h, sel_h, _ = nested(anat_design(FH, "hist_G0"), y449, splits449, 449)
    _cache.clear()
    d_h = float(np.abs(pred_h - ref.predicted.to_numpy()).max())
    ko2_sel = pd.read_csv(opened(KO2 / "selected_hyperparameters.tsv", "historical"), sep="\t")
    ko2_met = json.loads(opened(KO2 / "metrics.json", "historical").read_text())
    m_h = metrics(y449, pred_h)
    dm_h = max(abs(m_h[k] - ko2_met[k]) for k in ("mse", "rmse", "mae", "r2", "pearson", "spearman"))
    alpha_same = [s["alpha"] for s in sel_h] == ko2_sel.alpha.tolist()
    inner_d = float(np.max(np.abs(np.array([s["inner_pooled_mse"] for s in sel_h]) - ko2_sel.inner_pooled_mse.to_numpy())))
    cfg = C0["ko2cfg"]
    hist_policy_ok = (cfg["components_per_block"] == PER_BLOCK and cfg["architecture"] == "separate_pca_ridge"
                      and cfg["alpha_grid"] == list(ALPHAS) and cfg["blocks"] == ["psc_movie"]
                      and cfg["imaging_width"] == 126 and cfg["nuisance_columns"] == []
                      and ko2_sel.components.eq(8).all() and ko2_sel.eligible_candidates.eq(6).all())
    check("reproduction", "historical PCA policy = fixed 8 components (only alpha tuned, 6 candidates), alpha grid, no nuisance",
          hist_policy_ok, f"component_grid field {cfg['component_grid']} not used by separate_pca_ridge", stop=True)
    rep_rows = [dict(step="R1_file_features", description="K_O2 refit from historical anatomical_features.tsv with the re-expressed pipeline",
                     n=449, max_abs_prediction_difference=d_h, max_abs_metric_difference=dm_h,
                     max_abs_inner_mse_difference=inner_d, selected_alphas=",".join(f"{s['alpha']:g}" for s in sel_h),
                     alphas_identical=alpha_same, r2_new=m_h["r2"], r2_retained=ko2_met["r2"], mse_new=m_h["mse"],
                     mse_retained=ko2_met["mse"], tolerance_predictions=TOL["predictions_max_abs"],
                     tolerance_metrics=TOL["metrics_max_abs"],
                     status="PASS" if d_h <= TOL["predictions_max_abs"] and dm_h <= TOL["metrics_max_abs"] and alpha_same else "FAIL")]
    check("reproduction", "R1 K_O2 reproduction from historical features (predictions, alphas, metrics)",
          rep_rows[0]["status"] == "PASS", f"max|dpred|={d_h:.3g} max|dmetric|={dm_h:.3g}", stop=True)

    # ---------------------------------------------------------------- analysis roster
    if smoke:
        ids = sorted(sum([sorted(p for p in ids_all if C0["site"][p] == s)[:SMOKE] for s in ("HBNsiteCBIC", "HBNsiteRU")], []))
    else:
        ids = ids_all
    n = len(ids)
    pos_all = {p: i for i, p in enumerate(ids_all)}
    sub = np.array([pos_all[p] for p in ids])
    y = y449[sub]
    sites = np.array([C0["site"][p] for p in ids])
    splits = make_splits(ids, C0["outer"])
    D = np.array([[C0["age"][p], C0["sex"][p]] for p in ids])
    roster_df = pd.DataFrame(dict(participant_id=ids, site=sites, outer_fold=[
        next(k for k, f in enumerate(C0["outer"], 1) if p in set(f["val"])) for p in ids]))
    roster_df.to_csv(DEST / "participant_roster.tsv", sep="\t", index=False)
    fm = C0["fold_manifest"]
    fm[fm.participant_id.isin(ids)].to_csv(DEST / "fold_manifest.tsv", sep="\t", index=False)
    log(f"analysis roster n={n}")

    # ---------------------------------------------------------------- images
    recs = {}
    for p in ids:
        d = json.loads(opened(PROD / p / "processing_record.json", "production_record").read_text())
        if d["status"] != "COMPLETE" or d["scientific_inclusion"] != "INCLUDE_PAIRED":
            raise RuntimeError(f"production record {p}")
        recs[p] = d["output_sha256"]
    for p in ids:
        opened(PROD / p / "shared_mask.nii.gz", "image_mask")
        opened(PROD / p / "movie_sd.nii.gz", "image_movie")
    _W.update(affine=affine, ridx=ridx, ridx_d8=ridx_d8, lat_d8=lat_d8, n_verify=3)
    ctx = mp.get_context("fork")
    with ctx.Pool(WORKERS) as pool:
        mres = pool.map(w_mask, [(p, recs[p]["shared_mask.nii.gz"]) for p in ids], chunksize=8)
    check("inputs", "shared-mask checksums = production records", all(ok for _, ok, _ in mres), n, stop=True)
    U = np.unique(np.concatenate([m for _, _, m in mres]))
    del mres
    log(f"mask union columns {U.size}")
    NV = int(np.prod(SHAPE_D8))
    pool = ctx.Pool(WORKERS)  # forked before the large matrices are allocated
    XV = {r: np.full((n, U.size), np.nan, np.float32) for r in REPS if r != "D8"}
    XV["D8"] = np.full((n, NV), np.nan, np.float32)
    F = {r: np.full((n, 126), np.nan) for r in REPS}
    CNT = {r: np.zeros((n, 63), np.int64) for r in REPS}
    inv, flags_all = [], []
    t_img = time.time()
    with pool:
        for o in pool.imap_unordered(w_process, [(i, p, recs[p]) for i, p in enumerate(ids)], chunksize=2):
            if "error" in o:
                raise RuntimeError(f"image processing failed {o['pid']}:\n{o['error']}")
            i = o["i"]
            pm, pc = np.searchsorted(U, o["mask_idx"]), np.searchsorted(U, o["C_idx"])
            XV["G0"][i, pm] = o["vals"]["G0"]
            for r in ("G0m", "G4", "G8", "G12"):
                XV[r][i, pc] = o["vals"][r]
            XV["D8"][i] = o["vals"]["D8"]
            for r in REPS:
                F[r][i], CNT[r][i] = o["feats"][r], o["counts"][r]
            flags_all.append(dict(participant_id=o["pid"], **o["flags"]))
            inv.append(dict(participant_id=o["pid"], n_mask=o["n_mask"], n_common=o["n_common"], n_d8=o["n_d8"],
                            n_d8_lattice_mask=o["n_d8_lattice_mask"], **{f"n_valid_{g}": v for g, v in o["n_valid"].items()}))
            if len(inv) % 50 == 0:
                log(f"processed {len(inv)}/{n}")
    t_img = time.time() - t_img
    FL = pd.DataFrame(flags_all).set_index("participant_id").loc[ids]
    INV = pd.DataFrame(inv).set_index("participant_id").loc[ids]
    for col, area, text in [("sha_mask", "inputs", "shared-mask checksums (worker)"),
                            ("sha_movie", "inputs", "Movie PSC-SD map checksums = production records"),
                            ("geometry", "inputs", "original geometry 91x109x91, 2 mm, frozen affine"),
                            ("movie_finite_positive_in_mask", "inputs", "Movie values finite and positive in mask"),
                            ("movie_zero_outside_mask", "inputs", "Movie values zero outside mask"),
                            ("common_support_policy", "transforms", "common support = mask AND kernel mass >= 0.5 at G2,G4,G6,G8,G9,G12"),
                            ("d8_shape", "D8", "D8 lattice shape 23x28x23 for every participant"),
                            ("d8_equals_g12_at_sampled_coordinates", "D8", "D8 = G12 exactly at retained sampled coordinates"),
                            ("d8_support_equals_sampled_common_support", "D8", "D8 support = common support sampled at stride 4")]:
        check(area, text, bool(FL[col].all()), f"{int(FL[col].sum())}/{n}", stop=True)
    v5 = FL["stage5b_derive_identical"].dropna()
    check("transforms", "exact Stage 5B transformations: derive_movie == msi.derive (all six reps, common support)",
          len(v5) == min(3, n) and bool(v5.astype(bool).all()), f"{len(v5)} participants verified", stop=True)
    check("inputs", "Movie PSC-SD only: no Rest map or other modality opened",
          not any("rest_sd" in o["path"] for o in OPENED) and sum(o["kind"] == "image_movie" for o in OPENED) == n, n)
    log(f"image processing {t_img:.0f}s")

    # ---------------------------------------------------------------- G0 feature reproduction from maps
    FHs, CHs = FH[sub], CH[sub]
    fd = float(np.nanmax(np.abs(F["G0"] - FHs)))
    same_nan = np.array_equal(np.isnan(F["G0"]), np.isnan(FHs))
    check("reproduction", "R2 map-derived G0 regional mean/RMS = historical features (C-order atlas)",
          fd <= TOL["features_max_abs"] and same_nan and np.array_equal(CNT["G0"], CHs), f"max|d|={fd:.3g}", stop=True)
    # explicit wrong-order demonstration on the first participant
    img0, _ = ci.load_nii(opened(PROD / ids[0] / "movie_sd.nii.gz", "image_movie_check"))
    m0, _ = ci.load_nii(PROD / ids[0] / "shared_mask.nii.gz")
    v0 = np.where(np.asarray(m0.dataobj) > 0, np.asarray(img0.dataobj, np.float32).astype(np.float64), np.nan)
    fF, _ = regional(v0.reshape(-1, order="F"), [np.flatnonzero(r) for r in atlas])       # raw C rows on F image
    fFok, _ = regional(v0.reshape(-1, order="F"), ai.region_indices(atlas, "F"))        # converted rows
    check("atlas", "C-order vs Fortran-order: converted F rows reproduce C features; raw C rows on F image do not",
          np.allclose(fFok, F["G0"][0], equal_nan=True, rtol=0, atol=1e-12)
          and not np.allclose(fF, F["G0"][0], equal_nan=True), "verified on participant 1")
    rep_rows.append(dict(step="R2_map_features", description="G0 regional features recomputed from production Movie PSC-SD maps",
                         n=n, max_abs_feature_difference=fd, nan_pattern_identical=same_nan,
                         voxel_counts_identical=bool(np.array_equal(CNT["G0"], CHs)),
                         tolerance_features=TOL["features_max_abs"], status="PASS"))

    # ---------------------------------------------------------------- models
    t_mod = time.time()
    VP = {r: np.isfinite(XV[r]) for r in REPS}
    designs, preds, sels, infos = {}, {}, [], []

    def run(cfg, family, rep, variant, design):
        p, s, inf = nested(design, y, splits, n)
        preds[cfg] = p
        for row in s:
            sels.append(dict(configuration=cfg, family=family, representation=rep, variant=variant, **row))
        for row in inf:
            infos.append(dict(configuration=cfg, family=family, representation=rep, variant=variant, **row))
        m = metrics(y, p)
        log(f"{cfg:42s} R2={m['r2']:+.4f} MSE={m['mse']:.4f} alphas={[r['alpha'] for r in s]}")

    if not smoke:
        run("reproduction_map_G0", "anatomical", "G0", "reproduction", anat_design(F["G0"], "map_G0_repro"))
        d_m = float(np.abs(preds["reproduction_map_G0"] - ref.predicted.to_numpy()).max())
        m_m = metrics(y, preds["reproduction_map_G0"])
        dm_m = max(abs(m_m[k] - ko2_met[k]) for k in ("mse", "rmse", "mae", "r2", "pearson", "spearman"))
        al_m = [r["alpha"] for r in sels if r["configuration"] == "reproduction_map_G0"] == ko2_sel.alpha.tolist()
        rep_rows.append(dict(step="R3_map_predictions", description="K_O2 refit from map-derived G0 features (this pipeline)",
                             n=n, max_abs_prediction_difference=d_m, max_abs_metric_difference=dm_m,
                             selected_alphas=",".join(f"{r['alpha']:g}" for r in sels if r["configuration"] == "reproduction_map_G0"),
                             alphas_identical=al_m, r2_new=m_m["r2"], r2_retained=ko2_met["r2"], mse_new=m_m["mse"],
                             mse_retained=ko2_met["mse"], tolerance_predictions=TOL["predictions_max_abs"],
                             tolerance_metrics=TOL["metrics_max_abs"],
                             status="PASS" if d_m <= TOL["predictions_max_abs"] and dm_m <= TOL["metrics_max_abs"] and al_m else "FAIL"))
        check("reproduction", "R3 G0 reproduction from production maps (predictions, alphas, metrics)",
              rep_rows[-1]["status"] == "PASS", f"max|dpred|={d_m:.3g}", stop=True)
    pd.DataFrame(rep_rows).to_csv(DEST / "historical_reproduction.tsv", sep="\t", index=False)

    # D8-availability-matched G12 (diagnostic for the D8 - G12 decomposition)
    G12a = F["G12"].copy()
    G12a[np.isnan(F["D8"])] = np.nan
    for r in REPS:
        designs["anatomical", r] = anat_design(F[r], f"anat_{r}")
        designs["voxel", r] = voxel_design(XV[r], VP[r], f"vox_{r}", smoke)
    designs["anatomical", "G12_D8avail"] = anat_design(G12a, "anat_G12_D8avail")
    for fam in ("anatomical", "voxel"):
        for r in REPS:
            run(f"{fam}_imaging_{r}", fam, r, "imaging_only", designs[fam, r])
    run("anatomical_imaging_G12_D8avail", "anatomical", "G12|D8avail", "diagnostic_imaging_only",
        designs["anatomical", "G12_D8avail"])
    preds["demographic_mean"] = mean_baseline(y, splits, n)
    for nm, cols in (("age", [0]), ("sex", [1]), ("age_sex", [0, 1])):
        run(f"demographic_{nm}", "demographic", "none", nm, demo_design(D[:, cols], nm))
    for fam in ("anatomical", "voxel"):
        for r in REPS:
            run(f"{fam}_fusion_{r}", fam, r, "imaging_plus_age_sex", fusion_design(designs[fam, r], D))
    t_mod = time.time() - t_mod

    # training-only transformation checks (held-out invariance, score standardization)
    tr, va, _ = splits[0]
    half = va[: len(va) // 2]
    inv_ok, std_ok = True, True
    for fam in ("anatomical", "voxel"):
        for r in ("G0m", "G12", "D8"):
            x1, z1, _ = designs[fam, r](tr, va)
            x2, z2, _ = designs[fam, r](tr, half)
            tol = 1e-10 if fam == "anatomical" else 1e-4  # voxel projections are float32 (Stage 5A implementation)
            inv_ok &= bool(np.allclose(x1, x2, rtol=0, atol=tol) and np.allclose(z1[: len(half)], z2, rtol=0, atol=tol))
            std_ok &= bool(np.allclose(x1.mean(0), 0, atol=1e-8) and np.allclose(x1.std(0), 1, atol=1e-8))
    check("training-only", "held-out invariance: training transforms and test projections unchanged when half the test set is removed",
          inv_ok, "anatomical+voxel, G0m/G12/D8, outer fold 1")
    check("training-only", "PCA scores standardized with training mean/SD", std_ok, "mean 0, SD 1 on training")
    Ste = designs["voxel", "G12"](tr, va)
    sup_ok = Ste[2]["retained_features"] == int((VP["G12"][tr].mean(0) >= ci.VOX_COVERAGE).sum())
    check("training-only", "voxel eligibility (>=95%) computed from training participants only", sup_ok,
          Ste[2]["retained_features"])
    check("training-only", "anatomical imputation/scaling fitted on training (prior.standardize: SimpleImputer(median)+StandardScaler)",
          "SimpleImputer(strategy=\"median\"" in Path(prior.__file__).read_text(), "code inspected")

    # ---------------------------------------------------------------- tables
    configs = list(preds)
    meta = {}
    for c in configs:
        fam = c.split("_")[0] if not c.startswith("reproduction") else "anatomical"
        if c == "anatomical_imaging_G12_D8avail":
            meta[c] = ("anatomical", "G12|D8avail", "diagnostic_imaging_only")
        elif c.startswith("demographic"):
            meta[c] = ("demographic", "none", c.split("_", 1)[1])
        elif c.startswith("reproduction"):
            meta[c] = ("anatomical", "G0", "reproduction")
        else:
            _, var, r = c.split("_", 2)
            meta[c] = (fam, r, "imaging_only" if var == "imaging" else "imaging_plus_age_sex")
    rows = []
    for c in configs:
        for i, p in enumerate(ids):
            rows.append((p, sites[i], int(roster_df.outer_fold[i]), c, *meta[c], y[i], preds[c][i]))
    oof = pd.DataFrame(rows, columns=["participant_id", "site", "outer_fold", "configuration", "family", "representation",
                                      "variant", "observed", "predicted"])
    with gzip.open(DEST / "out_of_fold_predictions.tsv.gz", "wt") as fh:
        oof.to_csv(fh, sep="\t", index=False, float_format="%.17g")
    check("predictions", "exactly one finite OOF prediction per participant per configuration",
          all(np.isfinite(preds[c]).all() and len(preds[c]) == n for c in configs)
          and not oof.duplicated(["participant_id", "configuration"]).any(), f"{len(configs)} configurations x {n}")

    SEL = pd.DataFrame(sels)
    INF = pd.DataFrame(infos)
    SEL.to_csv(DEST / "hyperparameter_selection.tsv", sep="\t", index=False)
    Cm = ci.boot_counts(sites, B, BOOT_SEED)
    perf = []
    for c in configs:
        fam, r, var = meta[c]
        m = metrics(y, preds[c])
        rb = r2_boot(y, preds[c], Cm)
        lo, hi = boot_ci(rb, 0.05)
        inf = INF[INF.configuration == c]
        sc = SEL[SEL.configuration == c]
        perf.append(dict(configuration=c, family=fam, representation=r, variant=var, cohort=f"development_{n}",
                         condition="Movie PSC-SD" if fam != "demographic" else "none",
                         **{k: m[k] for k in ("n", "r2", "mse", "rmse", "mae", "pearson", "spearman", "bias",
                                              "predicted_sd", "calibration_slope")},
                         r2_boot_ci95_low=lo, r2_boot_ci95_high=hi,
                         delta_mse_vs_training_mean=m["mse"] - metrics(y, preds["demographic_mean"])["mse"],
                         selected_alphas=",".join(f"{a:g}" for a in sc.alpha) if len(sc) else "none (training mean)",
                         input_features=int(inf.input_features.iloc[0]) if len(inf) else 0,
                         retained_features_median=float(inf.retained_features.median()) if "retained_features" in inf and inf.retained_features.notna().any()
                         else (int(inf.input_features.iloc[0]) if len(inf) else 0),
                         train_missing_fraction_mean=float(inf.train_missing_fraction.mean()) if len(inf) else 0.0,
                         pca_components=",".join(sorted({str(int(v)) for v in inf.pca_components})) if len(inf) else "0"))
    PERF = pd.DataFrame(perf)
    PERF.to_csv(DEST / "performance_summary.tsv", sep="\t", index=False)
    fold_rows, site_rows = [], []
    for c in configs:
        for k in range(1, 6):
            ix = np.flatnonzero(roster_df.outer_fold.to_numpy() == k)
            if len(ix) > 2:
                fold_rows.append(dict(configuration=c, outer_fold=k, **metrics(y[ix], preds[c][ix])))
        for s in ("HBNsiteCBIC", "HBNsiteRU"):
            ix = np.flatnonzero(sites == s)
            site_rows.append(dict(configuration=c, site=s, **metrics(y[ix], preds[c][ix])))
    FOLD = pd.DataFrame(fold_rows)
    FOLD = FOLD.merge(SEL[["configuration", "outer_fold", "alpha", "inner_pooled_mse"]], how="left")
    FOLD = FOLD.merge(INF[["configuration", "outer_fold", "pca_components", "train_missing_fraction"]], how="left")
    FOLD.to_csv(DEST / "fold_performance.tsv", sep="\t", index=False)
    pd.DataFrame(site_rows).to_csv(DEST / "site_performance.tsv", sep="\t", index=False)

    e2 = {c: (preds[c] - y) ** 2 for c in configs}
    boot_store = {}
    prim, db = contrast("primary: anatomical G12 - G0m", "anatomical_imaging_G12", "anatomical_imaging_G0m", e2, y, Cm,
                        "anatomical", "primary")
    boot_store["primary"] = db
    pc = prim["ci95_low"] <= 0 <= prim["ci95_high"]
    prim["outcome_category"] = ("C: a clear difference is not established" if pc else
                                ("A: smoothing (G12) improves externalizing prediction" if prim["ci95_high"] < 0 else
                                 "B: smoothing (G12) reduces externalizing prediction performance"))
    prim["interpretation"] = "negative delta favours G12; interval conditional on the fitted CV models; no margin; not equivalence"
    pd.DataFrame([prim]).to_csv(DEST / "primary_comparison.tsv", sep="\t", index=False)
    sec = []
    for fam in ("anatomical", "voxel"):
        pairs = PLAN["secondary_contrasts"][fam]
        for a, b in pairs:
            row, db = contrast(f"{fam} {a} - {b}", f"{fam}_imaging_{a}", f"{fam}_imaging_{b}", e2, y, Cm, fam,
                               "secondary (exploratory)", m=len(pairs))
            sec.append(row)
            boot_store[row["contrast"]] = db
    for nm, a, b in (("anatomical D8 - G12: sampling component (D8 - G12 restricted to D8-available cells)", "anatomical_imaging_D8",
                      "anatomical_imaging_G12_D8avail"),
                     ("anatomical D8 - G12: regional-availability component (G12 restricted - G12)",
                      "anatomical_imaging_G12_D8avail", "anatomical_imaging_G12")):
        row, db = contrast(nm, a, b, e2, y, Cm, "anatomical", "decomposition diagnostic (nominal)")
        sec.append(row)
        boot_store[nm] = db
    SEC = pd.DataFrame(sec)
    SEC.to_csv(DEST / "secondary_comparisons.tsv", sep="\t", index=False)
    demo_rows = []
    for c in ("demographic_mean", "demographic_age", "demographic_sex", "demographic_age_sex"):
        row = PERF.set_index("configuration").loc[c].to_dict()
        row["configuration"] = c
        if c != "demographic_mean":
            cr, _ = contrast(f"{c} - training mean", c, "demographic_mean", e2, y, Cm, "demographic", "baseline (nominal)")
            row.update(delta_mse_vs_mean=cr["delta_mse"], delta_mse_vs_mean_ci95_low=cr["ci95_low"],
                       delta_mse_vs_mean_ci95_high=cr["ci95_high"])
        demo_rows.append(row)
    pd.DataFrame(demo_rows).to_csv(DEST / "demographic_baselines.tsv", sep="\t", index=False)
    inc = []
    for fam in ("anatomical", "voxel"):
        for r in REPS:
            cr, _ = contrast(f"{fam} {r}: imaging+age+sex - age+sex", f"{fam}_fusion_{r}", "demographic_age_sex", e2, y,
                             Cm, fam, "incremental utility (secondary, nominal)")
            pi = PERF.set_index("configuration")
            inc.append(dict(family=fam, representation=r, r2_age_sex=pi.loc["demographic_age_sex", "r2"],
                            r2_imaging_only=pi.loc[f"{fam}_imaging_{r}", "r2"], r2_combined=pi.loc[f"{fam}_fusion_{r}", "r2"],
                            incremental_r2=pi.loc[f"{fam}_fusion_{r}", "r2"] - pi.loc["demographic_age_sex", "r2"],
                            mse_age_sex=cr["mse_b"], mse_combined=cr["mse_a"], delta_mse_combined_minus_age_sex=cr["delta_mse"],
                            ci95_low=cr["ci95_low"], ci95_high=cr["ci95_high"], status=cr["status"],
                            note="combined R2 is not attributable to imaging alone"))
    INC = pd.DataFrame(inc)
    INC.to_csv(DEST / "demographic_incremental_utility.tsv", sep="\t", index=False)

    # representation inventory and regional coverage
    inv_rows = []
    for r in REPS:
        grid = "23x28x23 (4 mm lattice, 8 mm-scale)" if r == "D8" else "91x109x91 (2 mm)"
        if r == "G0":
            valid = INV.n_mask
        elif r == "D8":
            valid = INV.n_d8
        else:
            valid = INV.n_common
        inv_rows.append(dict(representation=r, family=FAMILY_OF[r], definition={
            "G0": "original Movie PSC-SD on the full production shared mask",
            "G0m": "original Movie PSC-SD on the common support C",
            "G4": "mask-aware Gaussian FWHM 4 mm (computed on the shared mask) restricted to C",
            "G8": "mask-aware Gaussian FWHM 8 mm restricted to C",
            "G12": "mask-aware Gaussian FWHM 12 mm restricted to C",
            "D8": "G12 sampled at C[::4,::4,::4], origin voxel (0,0,0)"}[r], grid=grid,
            full_grid_samples=int(np.prod(SHAPE_D8 if r == "D8" else SHAPE)),
            affine=json.dumps((aff_d8 if r == "D8" else affine).tolist()),
            valid_samples_median=float(valid.median()), valid_samples_min=int(valid.min()), valid_samples_max=int(valid.max()),
            voxel_matrix_columns_any_valid=int(VP[r].any(0).sum()),
            anatomical_cells_available_fraction=float(np.isfinite(F[r][:, ::2]).mean()),
            regions_available_all_participants=int(np.isfinite(F[r][:, ::2]).all(0).sum()),
            regions_unavailable_all_participants=int((~np.isfinite(F[r][:, ::2])).all(0).sum()),
            participants=n))
    pd.DataFrame(inv_rows).to_csv(DEST / "representation_inventory.tsv", sep="\t", index=False)
    cov = []
    for r in REPS:
        for k in range(63):
            av = np.isfinite(F[r][:, 2 * k])
            cov.append(dict(representation=r, region_index=k + 1, region=labels[k],
                            atlas_points=int(lat_d8[k]) if r == "D8" else int(atlas[k].sum()),
                            participants_available=int(av.sum()), fraction_available=float(av.mean()),
                            support_median=float(np.median(CNT[r][:, k])), support_min=int(CNT[r][:, k].min()),
                            eligibility=(f">= {D8_MIN_PTS} valid sampled points and >= {D8_MIN_COV:.0%} lattice coverage"
                                         if r == "D8" else f">= {NATIVE_MIN} valid voxel (historical K_O2 rule)")))
    COV = pd.DataFrame(cov)
    COV.to_csv(DEST / "regional_feature_coverage.tsv", sep="\t", index=False)

    # integrated table (Stage 7B sources)
    s7 = pd.read_csv(opened(S7B_SUMMARY, "stage7b"), sep="\t").set_index("representation")
    pi = PERF.set_index("configuration")
    integ = []
    for r in REPS:
        integ.append(dict(
            representation=r, family=FAMILY_OF[r], grid=s7.loc[r, "grid"], full_grid_samples=int(s7.loc[r, "full_grid_samples"]),
            valid_samples_median_movie_449_this_experiment=float(next(x for x in inv_rows if x["representation"] == r)["valid_samples_median"]),
            valid_samples_median_stage7b=float(s7.loc[r, "dev_valid_samples_median"]),
            temporal_subset_agreement_within_participant_389_signed_change=s7.loc[r, "within_signed_agreement"],
            temporal_subset_agreement_across_voxel_389_signed_change=s7.loc[r, "across_voxel_signed_agreement"],
            amplitude_retention_389_signed_change=s7.loc[r, "signed_rms_retention"],
            between_person_variance_retention_389_signed_change=s7.loc[r, "between_person_variance_retention"],
            condition_discrimination_development_449_paired_accuracy=s7.loc[r, "paired_accuracy_449"],
            condition_discrimination_locked_benchmark_121_paired_accuracy=s7.loc[r, "benchmark_paired_accuracy"],
            externalizing_anatomical_r2_movie_449=pi.loc[f"anatomical_imaging_{r}", "r2"],
            externalizing_anatomical_mse_movie_449=pi.loc[f"anatomical_imaging_{r}", "mse"],
            externalizing_anatomical_mae_movie_449=pi.loc[f"anatomical_imaging_{r}", "mae"],
            externalizing_voxel_r2_movie_449=pi.loc[f"voxel_imaging_{r}", "r2"],
            externalizing_voxel_mse_movie_449=pi.loc[f"voxel_imaging_{r}", "mse"],
            externalizing_voxel_mae_movie_449=pi.loc[f"voxel_imaging_{r}", "mae"],
            stage7b_source=str(S7B_SUMMARY.relative_to(ROOT)),
            note=("reliability/fidelity: signed Movie-minus-Rest change, 389-person cohort; condition discrimination: "
                  "Rest vs Movie paired accuracy (development 449; locked within-HBN benchmark 121, not external validation); "
                  f"externalizing: Movie-only maps, development {n}. Not a matched participant-level association.")))
    INTEG = pd.DataFrame(integ)
    INTEG.to_csv(DEST / "integrated_representation_summary.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- independent recalculation from saved predictions
    from scipy.stats import pearsonr, spearmanr
    back = pd.read_csv(DEST / "out_of_fold_predictions.tsv.gz", sep="\t", float_precision="round_trip")
    worst = 0.0
    for c, g in back.groupby("configuration"):
        o, p = g.observed.to_numpy(), g.predicted.to_numpy()
        r2 = 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)
        vals = dict(r2=r2, mse=np.mean((o - p) ** 2), mae=np.mean(np.abs(o - p)), pearson=pearsonr(o, p)[0],
                    spearman=spearmanr(o, p)[0])
        vals["rmse"] = np.sqrt(vals["mse"])
        worst = max(worst, max(abs(vals[k] - pi.loc[c, k]) / max(1.0, abs(pi.loc[c, k])) for k in vals))
    check("verification", "metrics independently recalculated from saved OOF file (relative to max(1,|value|))",
          worst <= 1e-10, f"max rel|d|={worst:.2e}")
    bp = back.pivot(index="participant_id", columns="configuration", values="predicted").loc[ids]
    bo = back.drop_duplicates("participant_id").set_index("participant_id").observed.loc[ids].to_numpy()
    dprim = float(np.mean((bp["anatomical_imaging_G12"] - bo) ** 2 - (bp["anatomical_imaging_G0m"] - bo) ** 2))
    dd = np.asarray((bp["anatomical_imaging_G12"] - bo) ** 2 - (bp["anatomical_imaging_G0m"] - bo) ** 2)
    rep_ok = all(abs(np.mean(dd[np.repeat(np.arange(n), Cm[b])]) - boot_store["primary"][b]) < 1e-12 for b in range(3))
    strat_ok = all(int(Cm[b, sites == s].sum()) == int((sites == s).sum()) for b in range(min(B, 200))
                   for s in ("HBNsiteCBIC", "HBNsiteRU"))
    check("statistics", "paired primary delta MSE recomputed from saved predictions (participant-aligned)",
          abs(dprim - prim["delta_mse"]) < 1e-12, f"{dprim:.6g}")
    check("statistics", "bootstrap replicates are site-stratified participant resamples (explicit replicate rebuild)",
          rep_ok and strat_ok and Cm.shape == (B, n), f"B={B}, seed={BOOT_SEED}")
    cap_a = set(PERF[(PERF.family == "anatomical")].pca_components)
    cap_v = set(PERF[(PERF.family == "voxel")].pca_components)
    check("models", "identical capacity within family (anatomical 8; voxel 64)",
          cap_a == {"8"} and (cap_v == {str(VOX_K)} or smoke), f"anatomical {cap_a}, voxel {cap_v}")
    check("models", "identical Ridge alpha grid and candidate count for every tuned configuration",
          SEL.eligible_candidates.eq(len(ALPHAS)).all() and set(SEL.alpha) <= set(ALPHAS), list(ALPHAS))
    check("models", "exactly six representations per family", sorted(set(PERF[PERF.variant == "imaging_only"].representation))
          == sorted(REPS), REPS)

    # ---------------------------------------------------------------- figures + figure source data
    fig_rows = figures(DEST, PERF, SEC, prim, INC, INTEG, n)
    with gzip.open(DEST / "figure_source_data.tsv.gz", "wt") as fh:
        pd.DataFrame(fig_rows).to_csv(fh, sep="\t", index=False)

    # ---------------------------------------------------------------- protection / access audit
    prot_after = {p: sha(Path(p)) for p in prot_before}
    check("protection", "no modification of historical outputs (K_O2, retained scripts, Stage 7B, locked benchmark, atlas, configs)",
          prot_after == prot_before, f"{len(prot_before)} files")
    bad = [o for o in OPENED if any(t in o["path"] for t in ("stage4_predictive_benchmark", "reserve", "locked_benchmark_v01/1",
                                                            "rest_sd", "benchmark_independence"))]
    check("protection", "no reserve, benchmark-subset or Rest-map file opened by this experiment", not bad, f"{len(OPENED)} opened")
    check("protection", "no permanent participant-level image written", not any(f.suffix in (".nii", ".gz", ".npy", ".npz")
          and f.name not in ("out_of_fold_predictions.tsv.gz", "figure_source_data.tsv.gz") for f in DEST.iterdir()), "result dir")
    pd.DataFrame(OPENED).groupby("kind").size().rename("files").reset_index().to_csv(DEST / "input_access_audit.tsv", sep="\t", index=False)

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    usage_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    runtime = time.time() - T0
    V = pd.DataFrame(CHECKS)
    V.to_csv(DEST / "verification.tsv", sep="\t", index=False)
    write_report(DEST, dict(job=JOB, smoke=SMOKE, n=n, runtime=runtime, t_img=t_img, t_mod=t_mod, rss=usage, rss_c=usage_c,
                            code_sha=code_sha, plan_sha=plan_sha, lib=lib, U=int(U.size), workers=WORKERS),
                 rep_rows, PERF, SEC, prim, INC, INTEG, COV, pd.DataFrame(inv_rows), V, SEL, pd.DataFrame(demo_rows))
    rsha = sha(DEST / "report.md")
    outputs = {f.name: sha(f) for f in sorted(DEST.rglob("*")) if f.is_file() and f.name not in ("log.txt", "completion.json")}
    nfail = int((V.status != "PASS").sum())
    ci.atomic_json(DEST / "completion.json", dict(
        status="COMPLETE" if nfail == 0 else "COMPLETE_WITH_FAILURES", job=JOB, smoke=SMOKE, n=n, checks=len(V),
        passed=int((V.status == "PASS").sum()), failed=nfail, runtime_s=round(runtime, 1),
        peak_rss_mb_main=round(usage, 1), peak_rss_mb_children=round(usage_c, 1), implementation_sha256=code_sha,
        plan_sha256=plan_sha, config_sha256=sha(DEST / "config.json"), imported_modules_sha256=lib,
        report_sha256=rsha, primary_outcome=prim["outcome_category"], outputs_sha256=outputs))
    log(f"DONE checks {len(V) - nfail}/{len(V)} PASS; report sha {rsha}")


# ============================================================================ figures
def figures(dest, PERF, SEC, prim, INC, INTEG, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
    fdir = dest / "figures"
    fdir.mkdir(exist_ok=True)
    src = []
    pi = PERF.set_index("configuration")
    xs = np.arange(len(REPS))
    cohort = f"Development cohort n = {n} (RU/CBIC), Movie PSC-SD, frozen 5-fold OOF"

    def save(fig, name):
        fig.savefig(fdir / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(fdir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def baselines(ax, extra=True):
        for c, ls, lab in (("demographic_mean", ":", "training mean"), ("demographic_age_sex", "--", "age + sex")):
            if c == "demographic_age_sex" and not extra:
                continue
            v = pi.loc[c, "r2"]
            ax.axhline(v, color=MUTED, ls=ls, lw=1)
            ax.text(len(REPS) - 0.45, v, f" {lab} ({v:+.3f})", va="bottom", fontsize=7, color=MUTED)

    for k, fam in enumerate(("anatomical", "voxel"), 1):
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        ax.axhline(0, color=INK, lw=0.8)
        for i, r in enumerate(REPS):
            c = f"{fam}_imaging_{r}"
            v, lo, hi = pi.loc[c, ["r2", "r2_boot_ci95_low", "r2_boot_ci95_high"]]
            col = COL[FAMILY_OF[r]]
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o" if r != "G0" else "s", color=col, ms=6, capsize=3, lw=1.2)
            ax.text(i + 0.12, v, f"{v:+.3f}", va="center", fontsize=7, color=INK)
            src.append(dict(figure=f"figure{k}", series=fam, representation=r, value=v, ci_low=lo, ci_high=hi, metric="pooled OOF R2"))
        baselines(ax)
        ax.set_xticks(xs, REPS)
        ax.set_xlim(-0.5, len(REPS) + 1.4)
        ax.set_ylabel("Pooled out-of-fold R² (95% bootstrap CI)")
        ttl = "Anatomical mean/RMS → PCA(8) → Ridge" if fam == "anatomical" else "Direct voxel PCA(64) → Ridge (secondary family)"
        ax.set_title(f"Figure {k}. Externalizing prediction — {ttl}\n{cohort}", fontsize=8.5, loc="left")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        save(fig, f"figure{k}_{fam}_performance")

    # Figure 3: paired delta MSE forest
    rows = [("PRIMARY anatomical G12 − G0m", prim, True)] + [(r.contrast, r._asdict(), False) for r in SEC.itertuples()]
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(rows) + 1.2))
    for i, (lab, r, isprim) in enumerate(rows):
        yv = len(rows) - 1 - i
        col = INK if isprim else ("#6a4ce2" if r["family"] == "anatomical" else "#1baf7a")
        if r.get("adj_ci_low") is not None and np.isfinite(r.get("adj_ci_low", np.nan)):
            ax.plot([r["adj_ci_low"], r["adj_ci_high"]], [yv, yv], color=col, lw=0.8, alpha=0.45)
        ax.plot([r["ci95_low"], r["ci95_high"]], [yv, yv], color=col, lw=2.2 if isprim else 1.6)
        ax.plot(r["delta_mse"], yv, "D" if isprim else "o", color=col, ms=6 if isprim else 4.5)
        src.append(dict(figure="figure3", series=r["family"], representation=lab, value=r["delta_mse"], ci_low=r["ci95_low"],
                        ci_high=r["ci95_high"], metric="delta MSE (nominal 95% CI)",
                        adj_ci_low=r.get("adj_ci_low"), adj_ci_high=r.get("adj_ci_high")))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), [lab for lab, _, _ in rows][::-1], fontsize=7)
    ax.set_xlabel("Paired ΔMSE (first − second); negative favours the first representation\n"
                  "thick: nominal 95% CI; thin faint: Bonferroni-adjusted within family (secondary, exploratory)")
    ax.set_title(f"Figure 3. Paired squared-error differences — {cohort}\n"
                 f"{B:,} site-stratified bootstrap replicates (seed {BOOT_SEED}); conditional on fitted CV models",
                 fontsize=8.5, loc="left")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "figure3_paired_delta_mse")

    # Figure 4: imaging vs demographic vs combined
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for ax, fam in zip(axs, ("anatomical", "voxel")):
        ax.axhline(0, color=INK, lw=0.8)
        for i, r in enumerate(REPS):
            a = pi.loc[f"{fam}_imaging_{r}", "r2"]
            b = pi.loc[f"{fam}_fusion_{r}", "r2"]
            ax.bar(i - 0.18, a, 0.34, color=COL[FAMILY_OF[r]], label="imaging only" if i == 0 else None)
            ax.bar(i + 0.18, b, 0.34, color=COL[FAMILY_OF[r]], alpha=0.45, hatch="///", edgecolor="white",
                   label="imaging + age + sex" if i == 0 else None)
            src += [dict(figure="figure4", series=f"{fam} imaging only", representation=r, value=a, metric="pooled OOF R2"),
                    dict(figure="figure4", series=f"{fam} imaging+age+sex", representation=r, value=b, metric="pooled OOF R2")]
        for c, ls, lab in (("demographic_mean", ":", "training mean"), ("demographic_age", "-.", "age"),
                           ("demographic_sex", (0, (5, 2, 1, 2, 1, 2)), "sex"), ("demographic_age_sex", "--", "age + sex")):
            v = pi.loc[c, "r2"]
            ax.axhline(v, color=MUTED, ls=ls, lw=1, label=f"{lab} ({v:+.3f})")
            src.append(dict(figure="figure4", series="demographic", representation=c, value=v, metric="pooled OOF R2"))
        ax.set_xticks(xs, REPS)
        ax.set_title("Anatomical PCA(8) Ridge" if fam == "anatomical" else "Voxel PCA(64) Ridge", fontsize=8.5)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Pooled out-of-fold R²")
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Figure 4. Imaging-only vs demographic-only vs combined — {cohort}\n"
                 "Combined R² is not attributable to imaging alone", fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "figure4_imaging_demographic_combined")

    # Figure 5: trade-offs (small multiples, separate axes; no cross-representation correlation)
    panels = [("temporal_subset_agreement_within_participant_389_signed_change", "Temporal-subset agreement\n(signed change, n=389)"),
              ("amplitude_retention_389_signed_change", "Spatial amplitude retention\n(signed change, n=389)"),
              ("between_person_variance_retention_389_signed_change", "Between-person variance retention\n(signed change, n=389)"),
              ("condition_discrimination_development_449_paired_accuracy", "Rest vs Movie paired accuracy\n(development, n=449)"),
              ("condition_discrimination_locked_benchmark_121_paired_accuracy", "Rest vs Movie paired accuracy\n(locked HBN benchmark, n=121)"),
              ("externalizing_anatomical_r2_movie_449", f"Externalizing R², anatomical\n(Movie, n={n})"),
              ("externalizing_voxel_r2_movie_449", f"Externalizing R², voxel\n(Movie, n={n})")]
    fig, axs = plt.subplots(1, len(panels), figsize=(13.5, 2.9))
    I = INTEG.set_index("representation")
    for ax, (col, lab) in zip(axs, panels):
        for i, r in enumerate(REPS):
            v = I.loc[r, col]
            ax.bar(i, v, 0.7, color=COL[FAMILY_OF[r]])
            src.append(dict(figure="figure5", series=col, representation=r, value=v, metric=lab.replace("\n", " ")))
        if "r2" in col:
            ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(xs, REPS, fontsize=6.5, rotation=90)
        ax.set_title(lab, fontsize=7)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    fig.suptitle("Figure 5. Spatial-processing profile across endpoints. Each panel has its own cohort, condition and scale; "
                 "panels are descriptive and are not a participant-level or cross-representation association.",
                 fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "figure5_tradeoff_profile")
    return src


# ============================================================================ report
def fmt(v, d=4):
    return "NA" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:+.{d}f}" if isinstance(v, float) else str(v))


def write_report(dest, R, rep_rows, PERF, SEC, prim, INC, INTEG, COV, INVT, V, SEL, DEMO):
    pi = PERF.set_index("configuration")
    L = []
    w = L.append
    w(f"# Multiscale clinical information preservation — externalizing prediction (multiscale_exp, job {R['job']})\n")
    w(("**SMOKE TEST — non-authoritative.** " if R["smoke"] else "") +
      "Post-Stage-7B exploratory development-cohort extension with an analysis plan fixed before execution "
      "(`config/analysis_plan.json`). Not confirmatory clinical validation; not external validation.\n")
    w("## 1. Historical reference reproduction (K_O2, job 9089186)\n")
    w("Verified historical policy: Movie PSC-SD 63-region region-major [mean, RMS] (126 features; support = any parcel "
      "voxel in the shared mask; C-order atlas rows, unaffected by the Stage 5 orientation defect) → training median "
      "imputation + StandardScaler → full-SVD PCA fixed at 8 components (only alpha tuned; the config's component_grid "
      "field is not used by `separate_pca_ridge`) → training standardization of PCA scores → Ridge, alpha grid "
      "[0.01 … 1000], pooled inner squared error, earliest alpha on ties, refit on outer training. The fixed 8-component "
      "capacity of the controlled comparison is therefore identical to the historical policy.\n")
    w("| step | description | max abs prediction diff | max abs metric diff | alphas | status |\n|---|---|---|---|---|---|")
    for r in rep_rows:
        w(f"| {r['step']} | {r['description']} | {r.get('max_abs_prediction_difference', r.get('max_abs_feature_difference', 'NA')):.3g} | "
          f"{r.get('max_abs_metric_difference', float('nan')):.3g} | {r.get('selected_alphas', '—')} | {r['status']} |")
    w(f"\nTolerances: features ≤ {TOL['features_max_abs']:g}, predictions ≤ {TOL['predictions_max_abs']:g}, "
      f"metrics ≤ {TOL['metrics_max_abs']:g}.\n")
    w("## 2. Cohort and folds\n")
    w(f"Exact frozen development cohort (n = {R['n']}{' smoke subset' if R['smoke'] else '; RU 266, CBIC 183'}), "
      "roster SHA-256 d86a97db…c800 (cohorts.json = K_O2 config = plan). Frozen adapter folds (5 outer × 4 inner; "
      "outer sizes 92/89/92/88/88) equal the frozen fold TSV and the K_O2 outer-fold assignment. Externalizing only "
      "(adapter parsed with a hook discarding other targets; values equal the K_O2 observed column exactly); age and sex "
      "read by column-restricted parsing; no missingness. Movie PSC-SD only (no Rest map opened).\n")
    w("## 3. Anatomical family (primary): imaging-only results\n")
    w("| representation | R² (pooled OOF) | 95% bootstrap CI | MSE | RMSE | MAE | Pearson | Spearman | alphas (folds 1–5) | missing fraction |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in REPS + ["G12_D8avail"]:
        c = f"anatomical_imaging_{r}"
        x = pi.loc[c]
        w(f"| {r if r != 'G12_D8avail' else 'G12|D8avail (diagnostic)'} | {x.r2:+.4f} | {x.r2_boot_ci95_low:+.4f} to {x.r2_boot_ci95_high:+.4f} | "
          f"{x.mse:.4f} | {x.rmse:.4f} | {x.mae:.4f} | {x.pearson:+.3f} | {x.spearman:+.3f} | {x.selected_alphas} | {x.train_missing_fraction_mean:.4f} |")
    w("\n## 4. Direct voxel PCA family (secondary): imaging-only results\n")
    w("| representation | R² (pooled OOF) | 95% bootstrap CI | MSE | MAE | Pearson | Spearman | alphas | eligible voxels (median) | components |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in REPS:
        x = pi.loc[f"voxel_imaging_{r}"]
        w(f"| {r} | {x.r2:+.4f} | {x.r2_boot_ci95_low:+.4f} to {x.r2_boot_ci95_high:+.4f} | {x.mse:.4f} | {x.mae:.4f} | "
          f"{x.pearson:+.3f} | {x.spearman:+.3f} | {x.selected_alphas} | {x.retained_features_median:.0f} | {x.pca_components} |")
    w("\nThe two families are different feature-extraction procedures; they are not pooled and neither is selected post hoc.\n")
    w("## 5. Demographic baselines\n")
    w("| baseline | R² | MSE | MAE | ΔMSE vs training mean (95% CI) |\n|---|---|---|---|---|")
    for r in DEMO.itertuples():
        d = getattr(r, "delta_mse_vs_mean", np.nan)
        ci_ = (f"{d:+.4f} ({r.delta_mse_vs_mean_ci95_low:+.4f} to {r.delta_mse_vs_mean_ci95_high:+.4f})"
               if isinstance(d, float) and np.isfinite(d) else "reference")
        w(f"| {r.configuration} | {r.r2:+.4f} | {r.mse:.4f} | {r.mae:.4f} | {ci_} |")
    w("\n## 6. Incremental imaging utility over age + sex (secondary, nominal)\n")
    w("| family | representation | R² age+sex | R² combined | ΔR² | ΔMSE combined − age+sex (95% CI) | status |\n|---|---|---|---|---|---|---|")
    for r in INC.itertuples():
        w(f"| {r.family} | {r.representation} | {r.r2_age_sex:+.4f} | {r.r2_combined:+.4f} | {r.incremental_r2:+.4f} | "
          f"{r.delta_mse_combined_minus_age_sex:+.4f} ({r.ci95_low:+.4f} to {r.ci95_high:+.4f}) | {r.status} |")
    w("\nCombined-model R² is not attributable to imaging alone.\n")
    w("## 7. Primary comparison: anatomical imaging-only G12 − G0m\n")
    w(f"ΔMSE = {prim['delta_mse']:+.5f} (95% CI {prim['ci95_low']:+.5f} to {prim['ci95_high']:+.5f}); "
      f"ΔR² = {prim['delta_r2']:+.5f} (95% CI {prim['delta_r2_ci95_low']:+.5f} to {prim['delta_r2_ci95_high']:+.5f}); "
      f"MSE G12 {prim['mse_a']:.5f}, G0m {prim['mse_b']:.5f}; {prim['bootstrap_replicates']:,} site-stratified replicates, "
      f"seed {BOOT_SEED}. Status: **{prim['status']}**. Outcome category: **{prim['outcome_category']}**. "
      "Negative ΔMSE favours G12. The interval is conditional on the fitted cross-validation models; no margin was used and "
      "a non-established difference is not equivalence.\n")
    w("## 8. Secondary contrasts (exploratory)\n")
    w("| contrast | ΔMSE | nominal 95% CI | adjusted CI (Bonferroni, within family) | nominal status |\n|---|---|---|---|---|")
    for r in SEC.itertuples():
        adj = (f"{r.adj_ci_low:+.4f} to {r.adj_ci_high:+.4f} ({r.adjustment})" if isinstance(getattr(r, "adj_ci_low", None), float)
               and np.isfinite(r.adj_ci_low) else "— (diagnostic, nominal only)")
        w(f"| {r.contrast} | {r.delta_mse:+.5f} | {r.ci95_low:+.5f} to {r.ci95_high:+.5f} | {adj} | {r.status} |")
    w("\nD8 − G12 (anatomical) is decomposed into a sampling component (D8 vs G12 restricted to the participant-specific "
      "D8-eligible regional cells) and a regional-availability component (G12 restricted vs full G12); the two components "
      "sum exactly to the D8 − G12 difference. In the voxel family D8 − G12 involves no regional aggregation, so it reflects "
      "sampling only (and the different PCA input dimensionality).\n")
    cv = COV.groupby("representation").agg(regions_all=("fraction_available", lambda s: int((s == 1).sum())),
                                            regions_none=("fraction_available", lambda s: int((s == 0).sum())),
                                            mean_fraction=("fraction_available", "mean")).loc[REPS]
    w("Regional feature availability (63 regions):\n")
    w("| representation | regions available for all participants | regions never available | mean availability |\n|---|---|---|---|")
    for r, x in cv.iterrows():
        w(f"| {r} | {int(x.regions_all)} | {int(x.regions_none)} | {x.mean_fraction:.3f} |")
    w("\n## 9. Integrated representation comparison (Stage 7B sources + new endpoints)\n")
    w("| rep | grid samples | valid (Movie 449) | agreement (389, signed) | amplitude retention (389) | between-person var. (389) | "
      "Rest/Movie acc. dev 449 | acc. locked benchmark 121 | ext. R² anat | ext. MSE anat | ext. MAE anat | ext. R² voxel |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in INTEG.itertuples():
        w(f"| {r.representation} | {r.full_grid_samples:,} | {r.valid_samples_median_movie_449_this_experiment:,.0f} | "
          f"{r.temporal_subset_agreement_within_participant_389_signed_change:.3f} | {r.amplitude_retention_389_signed_change:.3f} | "
          f"{r.between_person_variance_retention_389_signed_change:.3f} | {r.condition_discrimination_development_449_paired_accuracy:.3f} | "
          f"{r.condition_discrimination_locked_benchmark_121_paired_accuracy:.3f} | {r.externalizing_anatomical_r2_movie_449:+.4f} | "
          f"{r.externalizing_anatomical_mse_movie_449:.4f} | {r.externalizing_anatomical_mae_movie_449:.4f} | "
          f"{r.externalizing_voxel_r2_movie_449:+.4f} |")
    w("\nReliability/fidelity endpoints concern signed Movie-minus-Rest change in the 389-person cohort; condition "
      "discrimination concerns Rest vs Movie (development 449; locked within-HBN benchmark 121, not external validation); "
      "externalizing endpoints concern Movie-only maps in the development cohort. The table is descriptive: it is not a "
      "matched participant-level association, no correlation across the six deterministically related representations is "
      "computed, and no causal link between variance attenuation and clinical prediction is inferred.\n")
    w("## 10. Task-dependent trade-off\n")
    oc = prim["outcome_category"][0]
    w({"A": "Outcome A: G12 improved externalizing prediction relative to G0m. Together with Stage 7B (G12 higher reliability "
            "and condition discrimination) this does not indicate a trade-off for this task; it does not show that the removed "
            "variation was noise.",
       "B": "Outcome B: G12 reduced externalizing prediction relative to G0m while Stage 7B showed higher reliability and "
            "condition discrimination for G12; this supports a task-dependent trade-off in this development cohort. It does "
            "not prove that clinically relevant neural information was removed.",
       "C": "Outcome C: a clear G12 − G0m difference was not established. The experiment therefore does not demonstrate a "
            "task-dependent trade-off for externalizing prediction (nor equivalence)."}[oc] + "\n")
    w("## 11. Limitations\n")
    for t in ["Development cohort only, the same 449 participants used throughout the multiscale project (Movie PSC-SD was "
              "chosen because it gave the strongest retained externalizing result: a development-informed choice).",
              "Externalizing prediction is weak overall (historical R² ≈ 0.03); small R² differences are not clinically meaningful and "
              "no clinical applicability is claimed.",
              "Bootstrap intervals are conditional on the fitted cross-validation models (model-refitting variance is not included).",
              "Secondary contrasts and fusion analyses are exploratory; adjusted intervals are reported separately.",
              "D8 regional features use ≥3 sampled points and ≥50% lattice coverage, so regional availability differs from the "
              "native grid; the D8 − G12 decomposition is diagnostic.",
              "Native-grid regional support follows the historical K_O2 rule (≥1 valid voxel); smoothing changes regional "
              "values near the support boundary.",
              "Reliability, fidelity and condition-discrimination values come from different cohorts and measurement definitions "
              "(Stage 7B) and are not participant-matched to the clinical endpoint.",
              "The production preprocessing policy file carries the internal label PROPOSED_NOT_PRODUCTION_APPROVED (Stage 7B L26).",
              "No external validation was performed; the locked benchmark is a held-out evaluation within HBN."]:
        w(f"- {t}")
    w("\n## 12. Figures\n")
    for f in sorted((dest / "figures").glob("*.png")):
        w(f"- `figures/{f.name}` (+ PDF)")
    w("\n## 13. Execution\n")
    w(f"Job {R['job']}; workers {R['workers']}; runtime {R['runtime']:.0f} s (image processing {R['t_img']:.0f} s, models "
      f"{R['t_mod']:.0f} s); peak RSS (getrusage) main process {R['rss']:.0f} MB, largest waited-for child {R['rss_c']:.0f} MB (Slurm MaxRSS is authoritative); native voxel union "
      f"{R['U']:,} columns. Implementation SHA-256 {R['code_sha']}; plan SHA-256 {R['plan_sha']}.\n")
    w("## 14. Verification\n")
    w(f"{int((V.status == 'PASS').sum())}/{len(V)} checks PASS.\n")
    w("| area | check | status | value |\n|---|---|---|---|")
    for r in V.itertuples():
        w(f"| {r.area} | {r.check} | {r.status} | {r.value} |")
    w(f"\nResult directory: `{dest}`\n")
    (dest / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if DEST is not None and DEST.exists():
            pd.DataFrame(CHECKS).to_csv(DEST / "verification.tsv", sep="\t", index=False)
            ci.atomic_json(DEST / "completion.json", dict(status="FAILED", job=JOB, smoke=SMOKE,
                                                         error=traceback.format_exc().splitlines()[-1]))
        sys.exit(1)

# ---------------------------------------------------------------------------------------------------------------
# Copy-paste Slurm submission (from any directory):
#
# Bounded smoke test (20 participants per site; non-authoritative; writes .../multiscale_exp_smoke/<JOB>):
#   sbatch --export=ALL,ROOT=/scratch/taosif/HBN_FMRI,EXPERIMENT_NAME=multiscale_exp,SMOKE=20 --time=00:30:00 /scratch/taosif/HBN_FMRI/models/multiscale_clinical/scripts/multiscale_externalizing.slurm
#
# Full experiment (449 participants; authoritative; writes .../multiscale_exp/<JOB>):
#   sbatch --export=ALL,ROOT=/scratch/taosif/HBN_FMRI,EXPERIMENT_NAME=multiscale_exp /scratch/taosif/HBN_FMRI/models/multiscale_clinical/scripts/multiscale_externalizing.slurm
# ---------------------------------------------------------------------------------------------------------------
