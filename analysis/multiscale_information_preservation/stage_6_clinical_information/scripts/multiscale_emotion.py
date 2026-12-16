#!/usr/bin/env python3
"""Multiscale emotion-associated information preservation (emotion_preservation_exp) — final bounded extension.

Experiment A (primary): Positive vs Negative W2 emotion-weighted RMS map discrimination (paired ordering) across the
six spatial representations G0, G0m, G4, G8, G12, D8, with technical (A1), nonspatial (A2), anatomical PCA(8)
(A3, primary) and fusion (A4) feature sets; nested frozen folds; permutation test for the G0m baseline.
Experiment B (secondary): externalizing prediction with the verified historical E9 / DEM7 model (S_M + P + N
regional features, PCA-tuned Ridge with raw sex) and its Movie-only (E0 DEM7) and sex-only counterparts.

Analysis plan fixed before execution: config/analysis_plan.json. Development maximum-availability cohort (425) only.
No reserve participants, outcomes, images or benchmark subset lists are read; no Rest maps are opened; no raw fMRI is
reprocessed; no participant-level transformed images are written. "Positive"/"negative" refer to stimulus annotation
weighting, not participants' experienced emotions or the sign of the BOLD signal.
"""
import gzip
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

T0 = time.time()
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.getenv("ROOT", SCRIPT_DIR.parents[3])).resolve()
os.environ.setdefault("ROOT", str(ROOT))
EXPERIMENT = os.getenv("EXPERIMENT_NAME", "emotion_preservation_exp")
SMOKE = int(os.getenv("SMOKE", "0"))
JOB = os.getenv("SLURM_JOB_ID", "interactive")
DEST = Path(os.environ["DEST"]) if os.getenv("DEST") else None
WORKERS = int(os.getenv("SLURM_CPUS_PER_TASK", "4"))

BASE = ROOT / "models/multiscale_emotion"
PLAN_FILE = SCRIPT_DIR.parent / "config/multiscale_emotion.json"
CLIN = ROOT / "models/multiscale_clinical"
RET = Path(os.environ.get("HBN_RETAINED_RESULTS", ROOT / "models/retained_validation_results"))
E9DIR = RET / "externalizing/emotion_movie_sex"
EMO = ROOT / "processed/emotion_aware/w2_rms_v01"
PRODRUN = ROOT / "scripts/preprocessing/stage_3/emotion_aware/results/emotion_production_v01/8855623"
EMO_VALID = SCRIPT_DIR / "replay_support"
S5B = ROOT / "analysis/multiscale_information_preservation/stage_5_condition_information/results/multiscale_condition_information_v01/9852405"
CLIN_JOB = CLIN / "results/externalizing/movie_pscsd/multiscale_exp/10298902"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(EMO_VALID))
import multiscale_externalizing as mx  # noqa: E402  (completed clinical experiment: derive_movie, regional, loaders)
ai, ci, msi, feas, prior = mx.ai, mx.ci, mx.msi, mx.feas, mx.prior
import demographic_regression as dem  # noqa: E402  (historical DEM fit_models / ridge_path, unmodified)
import phase_2 as p2  # noqa: E402  (verified W2 annotation reconstruction)
p1 = p2.p1
from sklearn.preprocessing import StandardScaler  # noqa: E402

PLAN = json.loads(PLAN_FILE.read_text())
REPS = PLAN["representations"]
CS = PLAN["experiment_A"]["C_grid"]
B = 500 if SMOKE else PLAN["bootstrap"]["replicates"]
BOOT_SEED = PLAN["bootstrap"]["seed"]
N_PERM = 20 if SMOKE else 200
PERM_SEED = 20261214
TOL = PLAN["reproduction_tolerance"]
SHAPE, S8 = mx.SHAPE, mx.S8
MAPS = ("movie", "positive", "negative")
FAMILY_OF = mx.FAMILY_OF
COL = mx.COL
EXPECTED = dict(
    e9_predictions="7593e8d086733919a5af2b7aa11efcdad2befa557a2951c8f76d5e4470923681",
    e9_config="b44670370ad6d58a9bd7010a58208463237e8b9210d4a73289903916e82aaf00",
    roster425="62a610eb0d1f71de4ac2cde29e321c3391b135f946c0dce5971e1590cdf43679",
    weights_positive="a4dbe385c6ab3ccf15f527c701beff53c62ec6fa19c02ec1514d7d2da213060f",
    weights_negative="61436b8b52cd270d5ea4dfe60e3723a21be2dfe172e6efed44eb8f44e0358242",
    annotation_10hz="575e8239e79ddb88a21cb5bb7e31116c7c526204dee1fa8dd7a3335babd3ad2b",
    clin_report="7d6198b3cf99778120e41916b9192dc73652f2c8918b7ef0323ffa4fec213610",
)
OPENED, CHECKS = mx.OPENED, mx.CHECKS
check, opened, sha, log = mx.check, mx.opened, mx.sha, mx.log
warnings.filterwarnings("ignore", message="Mean of empty slice")
TECH_NAMES = ["kish_ess", "retained_weight_fraction", "episode_count", "max_episode_share",
              "weighted_centroid_s", "weighted_sd_s"]


# ============================================================================ data shim for historical DEM code
class Shim:
    """Minimal stand-in for emotion_regression.Data: ids (sorted 449), design, y, x, frozen splits."""

    def __init__(self, ids, y, frozen, x):
        self.ids, self.y, self.frozen, self.x = ids, {"externalizing": y}, frozen, x
        self.design = {p: i for i, p in enumerate(ids)}

    def splits(self, participants):
        participants = set(participants)

        def restricted(split, parent):
            tr, va = [[p for p in split[k] if p in participants] for k in ("train", "val")]
            prior.split_check(tr, va, parent)
            return np.asarray([self.design[p] for p in tr]), np.asarray([self.design[p] for p in va])
        for fold in self.frozen:
            outer = restricted(fold, participants)
            parent = set(np.asarray(self.ids)[outer[0]])
            yield outer, [restricted(s, parent) for s in fold["inner"]]


def run_dem(shim, spec, age, sex, roster, model):
    out = dem.fit_models(shim, spec, age, sex, "externalizing", roster, [(model, False)])[model, False]
    pred = pd.DataFrame(out[0]).sort_values("participant_id").reset_index(drop=True)
    return pred, pd.DataFrame(out[1])


# ============================================================================ workers
_W = {}


def w_process(args):
    i, pid, exp = args
    try:
        mimg, hm = ci.load_nii(mx.PROD / pid / "shared_mask.nii.gz")
        aff = _W["affine"]
        mask = np.asarray(mimg.dataobj) > 0
        flags = dict(sha_mask=hm == exp["shared_mask.nii.gz"], geometry=bool(mimg.shape == SHAPE
                     and np.allclose(mimg.affine, aff, atol=1e-4)))
        vols = {}
        for m in MAPS:
            path = mx.PROD / pid / "movie_sd.nii.gz" if m == "movie" else EMO / pid / f"{m}_rms.nii.gz"
            img, h = ci.load_nii(path)
            flags[f"sha_{m}"] = h == exp[m]
            flags["geometry"] &= bool(img.shape == SHAPE and np.allclose(img.affine, aff, atol=1e-4)
                                      and np.allclose(img.header.get_zooms()[:3], 2.0))
            v = np.asarray(img.dataobj, dtype=np.float32)
            flags[f"{m}_finite_positive_in_mask"] = bool(np.all(np.isfinite(v[mask])) and np.all(v[mask] > 0))
            flags[f"{m}_zero_outside_mask"] = bool(np.all(v[~mask] == 0))
            vols[m] = v
        mstar = mask.copy()
        for v in vols.values():
            mstar &= np.isfinite(v) & (v > 0)
        flags["support_equals_shared_mask"] = bool(np.array_equal(mstar, mask))
        reps, Cs = {}, {}
        for m in MAPS:
            reps[m], Cs[m], valid = mx.derive_movie(vols[m], mstar)
        flags["common_support_identical_across_maps"] = bool(all(np.array_equal(Cs[m], Cs["movie"]) for m in MAPS))
        C = Cs["movie"]
        flags["d8_equals_g12_at_sampled_coordinates"] = bool(all(np.array_equal(reps[m]["D8"], reps[m]["G12"][::S8, ::S8, ::S8],
                                                                                equal_nan=True) for m in MAPS))
        flags["d8_shape"] = bool(all(reps[m]["D8"].shape == mx.SHAPE_D8 for m in MAPS))
        if i < _W["n_verify"]:
            ok = True
            for m in MAPS:
                ref, Cr, _, _ = msi.derive(vols[m], vols[m], mask)
                ok &= np.array_equal(Cr, C) and all(np.array_equal(ref[r][1], reps[m][r], equal_nan=True) for r in REPS)
            flags["stage5b_derive_identical"] = bool(ok)
        feats, counts, stats, qsum, srt = {}, {}, {}, {}, {}
        for m in MAPS:
            for r in REPS:
                flat = reps[m][r].ravel()
                if r == "D8":
                    feats[m, r], counts[m, r] = mx.regional(flat, _W["ridx_d8"], _W["lat_d8"])
                else:
                    feats[m, r], counts[m, r] = mx.regional(flat, _W["ridx"])
                if m != "movie":
                    v = flat[np.isfinite(flat)].astype(np.float32)
                    stats[m, r] = ci.stats13(v)
                    qsum[m, r] = np.quantile(v, (np.arange(ci.N_QSUM) + 0.5) / ci.N_QSUM).astype(np.float32)
                    srt[m, r] = np.sort(v)
        out = dict(i=i, pid=pid, flags=flags, feats=feats, counts=counts, stats=stats, qsum=qsum, sorted=srt,
                   n_mask=int(mask.sum()), n_common=int(C.sum()), n_d8=int(np.isfinite(reps["movie"]["D8"]).sum()))
        if i == 0:
            z = 48
            out["example"] = {(m, r): (reps[m][r][:, :, z // S8] if r == "D8" else reps[m][r][:, :, z]).astype(np.float32)
                              for m in ("positive", "negative") for r in REPS}
        return out
    except Exception:
        return dict(i=i, pid=pid, error=traceback.format_exc())


# ============================================================================ Experiment A machinery
def softplus(x):
    return np.logaddexp(0.0, x)


def rows(p):
    return np.column_stack([2 * p, 2 * p + 1]).ravel()


def paired(z):
    m = z[1::2] - z[0::2]
    return m, (m > 0) + 0.5 * (m == 0)


def classify(design, y, splits, cache_key):
    """Nested frozen folds; pooled inner paired ranking loss; ties -> smaller C; one logit per image."""
    n2 = len(y)
    logit = np.full(n2, np.nan)
    sel = []
    for k, (tr, va, inner) in enumerate(splits, 1):
        losses, cnt = np.zeros(len(CS)), 0
        for a, b in inner:
            Xa, Xb = design(a, b)
            for j, C in enumerate(CS):
                m, conv = ci.fit_lr(Xa, y[rows(a)], C)
                z = m.decision_function(Xb)
                yb = y[rows(b)]
                zp = np.where(yb[1::2] == 1, z[1::2], z[0::2])
                zn = np.where(yb[1::2] == 1, z[0::2], z[1::2])
                losses[j] += softplus(-(zp - zn)).sum()
            cnt += len(b)
        losses /= cnt
        j = min(range(len(CS)), key=lambda j: (round(losses[j], 10), CS[j]))
        Xt, Xv = design(tr, va)
        m, conv = ci.fit_lr(Xt, y[rows(tr)], CS[j])
        logit[rows(va)] = m.decision_function(Xv)
        sel.append(dict(configuration=cache_key, outer_fold=k, C=CS[j], inner_ranking_loss=losses[j],
                        converged=conv, **{f"inner_loss_C_{c:g}": l for c, l in zip(CS, losses)}))
    return logit, sel


def a_metrics(z, ids_pos, sites_p):
    from sklearn.metrics import roc_auc_score
    y = np.tile([0, 1], len(z) // 2)
    zz = z[np.sort(np.concatenate([2 * ids_pos, 2 * ids_pos + 1]))]
    yy = np.tile([0, 1], len(zz) // 2)
    m, c = paired(zz)
    pred = (zz > 0).astype(int)
    sens, spec = (pred[yy == 1] == 1).mean(), (pred[yy == 0] == 0).mean()
    return dict(n_participants=len(m), paired_ordering_accuracy=float(c.mean()),
                paired_ranking_loss=float(softplus(-m).mean()), auroc=float(roc_auc_score(yy, zz)),
                balanced_accuracy_logit0=float((sens + spec) / 2), median_margin=float(np.median(m)),
                tied_pairs=int((m == 0).sum()))


# ============================================================================ main
def main():
    global DEST
    smoke = bool(SMOKE)
    if DEST is None:
        DEST = BASE / "results" / (EXPERIMENT + ("_smoke" if smoke else "")) / JOB
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "experiment_A").mkdir(exist_ok=True)
    (DEST / "experiment_B").mkdir(exist_ok=True)
    (DEST / "figures").mkdir(exist_ok=True)
    log(f"multiscale_emotion job={JOB} smoke={SMOKE} workers={WORKERS} dest={DEST}")
    code_sha, plan_sha = sha(Path(__file__)), sha(PLAN_FILE)
    lib = {n: sha(Path(m.__file__)) for n, m in (("multiscale_externalizing", mx), ("atlas_indexing", ai),
                                                 ("condition_information", ci), ("multiscale_condition_information", msi),
                                                 ("reconfiguration_feasibility", feas), ("emotion_regression", prior),
                                                 ("demographic_regression", dem), ("phase_2", p2), ("phase_1", p1))}
    protected = [E9DIR / f for f in sorted(os.listdir(E9DIR))]
    protected += [RET / "scripts" / f for f in sorted(os.listdir(RET / "scripts")) if f.endswith(".py")]
    protected += [PRODRUN / f for f in ("anatomical_features.tsv", "representation_manifest.tsv", "config.json",
                                        "completion.json", "report.md")]
    protected += [CLIN_JOB / "report.md", CLIN_JOB / "completion.json", Path(mx.__file__),
                  mx.S7B / "report.md", mx.S7B / "completion.json", mx.S7B_SUMMARY, mx.LOCKED / "report.md",
                  mx.LOCKED / "completion.json", S5B / "out_of_fold_predictions.tsv.gz", ai.ATLAS, mx.ADAPTER,
                  p1.FILES["high"], EMO_VALID / "phase_1.py", EMO_VALID / "phase_2.py",
                  Path(ci.__file__), Path(msi.__file__), Path(feas.__file__), Path(ai.__file__)]
    prot_before = {str(p): sha(p) for p in protected}
    check("protection", "completed clinical experiment report unchanged (10298902)",
          prot_before[str(CLIN_JOB / "report.md")] == EXPECTED["clin_report"], EXPECTED["clin_report"][:16], stop=True)
    config = dict(experiment=EXPERIMENT, job=JOB, smoke=SMOKE, dest=str(DEST), plan=PLAN, plan_sha256=plan_sha,
                  implementation_sha256=code_sha, imported_modules_sha256=lib, bootstrap_replicates=B,
                  bootstrap_seed=BOOT_SEED, permutations=N_PERM, permutation_seed=PERM_SEED, C_grid=CS,
                  workers=WORKERS, environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                                                    pandas=pd.__version__, sklearn=__import__("sklearn").__version__))
    ci.atomic_json(DEST / "config.json", config)

    # ---------------------------------------------------------------- atlas
    res = ai.self_test()
    check("atlas", "atlas_indexing.self_test incl. wrong-order detection", all(ok for _, ok, _ in res), f"{len(res)} tests",
          stop=True)
    atlas, labels, affine, plan = ai.load_atlas(verify=True)
    ridx = ai.region_indices(atlas, "C")
    rows_d8 = ai.atlas_volume(atlas)[:, ::S8, ::S8, ::S8].reshape(63, -1)
    ridx_d8 = [np.flatnonzero(r) for r in rows_d8]
    lat_d8 = rows_d8.sum(1).astype(float)
    aff_d8 = affine @ np.diag([S8, S8, S8, 1.0])
    lat_ijk = np.array(np.unravel_index(np.arange(int(np.prod(mx.SHAPE_D8))), mx.SHAPE_D8, order="C"))
    nat_flat = np.ravel_multi_index(tuple(lat_ijk * S8), SHAPE, order="C")
    check("D8", "D8 23x28x23, stride 4, origin (0,0,0), affine = native x diag(4,4,4,1); sampled atlas = atlas at physical native voxels",
          mx.SHAPE_D8 == (23, 28, 23) and np.allclose((aff_d8[:3, :3] @ lat_ijk + aff_d8[:3, 3:4]).T,
                                                      ai.world_mm(nat_flat, "C", affine))
          and np.array_equal(rows_d8, atlas[:, nat_flat]), aff_d8.tolist(), stop=True)

    # ---------------------------------------------------------------- cohort, folds, outcome, demographics
    C0 = mx.load_cohort()     # 449 checks: roster, adapter folds, externalizing only, age/sex (column-restricted)
    ids449 = C0["ids"]
    man = pd.read_csv(opened(PRODRUN / "representation_manifest.tsv", "emotion_manifest"), sep="\t",
                      dtype={"participant_id": str})
    man = man[man.representation.isin(["positive", "negative"])]
    comp = man[man.status == "COMPLETE"].groupby("participant_id").representation.nunique()
    roster425 = sorted(comp.index[comp == 2])
    e9cfg = json.loads(opened(E9DIR / "config.json", "historical").read_text())
    check("cohort", "maxavail_425 roster: 449 with COMPLETE Positive and Negative maps; SHA-256 = E9 config = plan",
          len(roster425) == 425 and set(roster425) <= set(ids449)
          and prior.roster_key(roster425) == e9cfg["roster_sha256"] == PLAN["cohort"]["roster_sha256"] == EXPECTED["roster425"],
          len(roster425), stop=True)
    sizes = [len([p for p in f["val"] if p in set(roster425)]) for f in C0["outer"]]
    site425 = pd.Series({p: C0["site"][p] for p in roster425}).value_counts().to_dict()
    check("folds", "425 outer-fold sizes 87/86/89/84/79 (frozen 449 folds restricted)", sizes == PLAN["cohort"]["outer_fold_sizes"],
          f"{sizes}; sites {site425}", stop=True)
    e9pred = pd.read_csv(opened(E9DIR / "predictions.tsv", "historical"), sep="\t", float_precision="round_trip",
                         dtype={"participant_id": str}).sort_values("participant_id").reset_index(drop=True)
    check("reproduction", "E9 DEM7 retained predictions / config SHA-256",
          sha(E9DIR / "predictions.tsv") == EXPECTED["e9_predictions"] and sha(E9DIR / "config.json") == EXPECTED["e9_config"],
          "match", stop=True)
    of = {p: k for k, f in enumerate(C0["outer"], 1) for p in f["val"]}
    check("folds", "E9 retained outer folds and observed externalizing identical to frozen adapter values",
          e9pred.participant_id.tolist() == roster425 and all(of[r.participant_id] == r.outer_fold
                                                               and C0["y"][r.participant_id] == r.observed for r in e9pred.itertuples()),
          "425", stop=True)
    y449 = np.array([C0["y"][p] for p in ids449])
    age449 = np.array([C0["age"][p] for p in ids449])
    sex449 = np.array([C0["sex"][p] for p in ids449])

    # ---------------------------------------------------------------- annotation provenance and eligibility
    src, _, parts, _, achecks = p2.annotations()
    opened(p1.FILES["high"], "annotation_10Hz")
    W = {e: src["high"][e] for e in ("positive", "negative")}
    check("annotation", "W2 annotation weights recomputed from the 10 Hz EmoCodes CSV equal production weight hashes",
          sha(p1.FILES["high"]) == EXPECTED["annotation_10hz"]
          and all(prior.hashlib.sha256(np.asarray(W[e], "<f8").tobytes()).hexdigest() == EXPECTED[f"weights_{e}"] for e in W)
          and all(c["max_error"] == 0 for c in achecks), "positive/negative", stop=True)
    times = p2.FRAMES
    qc_rows, meta = [], {}
    for p in roster425:
        md = json.loads(opened(EMO / p / "metadata.json", "emotion_metadata").read_text())
        keep = np.isin(p2.INDICES, md["identity"]["retained"]["movie"])
        meta[p] = md
        for e in ("positive", "negative"):
            s = p1.support(W[e], parts[e], keep)
            old = md["identity"]["support"][e]
            row = man[(man.participant_id == p) & (man.representation == e)].iloc[0]
            wk = W[e][keep]
            cen = float((wk * times[keep]).sum() / wk.sum())
            sd_ = float(np.sqrt((wk * (times[keep] - cen) ** 2).sum() / wk.sum()))
            qc_rows.append(dict(participant_id=p, site=C0["site"][p], map=e, retained_frames=int(keep.sum()),
                                kish_ess=s["ess"], retained_weight_fraction=s["retained_mass"],
                                episode_count=s["episode_count"], max_episode_share=s["max_episode_share"],
                                weighted_centroid_s=cen, weighted_sd_s=sd_, eligible=s["eligible"],
                                matches_production_metadata=bool(np.allclose([s["ess"], s["retained_mass"], s["max_episode_share"]],
                                                                             [old["ess"], old["retained_mass"], old["max_episode_share"]])
                                                                 and s["episode_count"] == old["episode_count"]
                                                                 and np.isclose(s["ess"], row.ess)
                                                                 and s["episode_count"] == row.episode_count),
                                map_sha256_manifest=row.sha256, metadata_sha256=md["output"][e]["sha256"]))
        wp, wn = W["positive"][keep], W["negative"][keep]
        a_, b_ = wp / wp.sum(), wn / wn.sum()
        qc_rows[-1].update(pos_neg_overlap_coefficient=float(np.minimum(a_, b_).sum()),
                           pos_neg_cosine=float(a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_)),
                           pos_neg_pearson=float(np.corrcoef(a_, b_)[0, 1]))
        qc_rows[-2].update(pos_neg_overlap_coefficient=qc_rows[-1]["pos_neg_overlap_coefficient"],
                           pos_neg_cosine=qc_rows[-1]["pos_neg_cosine"], pos_neg_pearson=qc_rows[-1]["pos_neg_pearson"])
    QC = pd.DataFrame(qc_rows)
    QC.to_csv(DEST / "emotion_weight_qc.tsv", sep="\t", index=False)
    crit = PLAN_C = p2.SUPPORT_CRITERIA
    elig_ok = bool(((QC.kish_ess >= crit["ess"]) & (QC.retained_weight_fraction >= crit["mass"])
                    & (QC.episode_count >= crit["episodes"]) & (QC.max_episode_share <= crit["maximum_episode_share"])).all()
                   and QC.eligible.all())
    check("annotation", "historical eligibility (ESS >= 30, retained weight >= 0.8, >= 3 episodes, max episode share <= 0.5) for both maps of all 425",
          elig_ok, f"{len(QC)} maps", stop=True)
    check("annotation", "per-participant support recomputed from weights + censoring equals production metadata and manifest",
          QC.matches_production_metadata.all() and (QC.map_sha256_manifest == QC.metadata_sha256).all(), len(QC), stop=True)
    full_a, full_b = W["positive"] / W["positive"].sum(), W["negative"] / W["negative"].sum()
    overlap_full = dict(overlap_coefficient=float(np.minimum(full_a, full_b).sum()),
                        cosine=float(full_a @ full_b / np.linalg.norm(full_a) / np.linalg.norm(full_b)),
                        pearson=float(np.corrcoef(full_a, full_b)[0, 1]),
                        positive_centroid_s=float((full_a * times).sum()), negative_centroid_s=float((full_b * times).sum()))
    log("temporal overlap (full grid)", overlap_full)

    # ---------------------------------------------------------------- historical E9 DEM7 reproduction (file features)
    hf = pd.read_csv(opened(mx.HIST_FEATURES, "historical_features"), sep="\t", float_precision="round_trip",
                     usecols=["participant_id", "representation", "parcel_index", "voxel_count", "spatial_mean", "spatial_rms"],
                     dtype={"participant_id": str})
    pos449 = {p: i for i, p in enumerate(ids449)}
    XH, CH = {}, {}
    for blk, rep_name in (("S_M", "movie_psc_sd"), ("P", "positive"), ("N", "negative")):
        g = hf[hf.representation == rep_name].sort_values(["participant_id", "parcel_index"])
        XH[blk] = np.full((449, 126), np.nan)
        CH[blk] = np.zeros((449, 63))
        pids = g.participant_id.unique()
        XH[blk][[pos449[p] for p in pids]] = g[["spatial_mean", "spatial_rms"]].to_numpy().reshape(-1, 126)
        CH[blk][[pos449[p] for p in pids]] = g.voxel_count.to_numpy().reshape(-1, 63)
    reg = prior.registry()
    shim_h = Shim(ids449, y449, C0["outer"], XH)
    pred_h, sel_h = run_dem(shim_h, reg["E9"], age449, sex449, roster425, 7)
    e9sel = pd.read_csv(opened(E9DIR / "selected_hyperparameters.tsv", "historical"), sep="\t")
    e9met = json.loads(opened(E9DIR / "metrics.json", "historical").read_text())
    d_h = float(np.abs(pred_h.predicted.to_numpy() - e9pred.predicted.to_numpy()).max())
    m_h = prior.metrics(pred_h.observed, pred_h.predicted)
    dm_h = max(abs(m_h[k] - e9met[k]) for k in ("mse", "rmse", "mae", "r2", "pearson", "spearman"))
    hp_same = (sel_h.components.tolist() == e9sel.components.tolist() and sel_h.alpha.tolist() == e9sel.alpha.tolist()
               and np.allclose(sel_h.pooled_inner_mse, e9sel.pooled_inner_mse, rtol=0, atol=1e-12)
               and sel_h.eligible_candidates.tolist() == e9sel.eligible_candidates.tolist())
    rep_rows = [dict(step="R1_file_features", description="E9 DEM7 refit from historical anatomical_features.tsv via demographic_regression.fit_models",
                     n=len(pred_h), max_abs_prediction_difference=d_h, max_abs_metric_difference=dm_h,
                     hyperparameters_identical=hp_same,
                     selected=";".join(f"k{c}/a{a:g}" for c, a in zip(sel_h.components, sel_h.alpha)),
                     r2_new=m_h["r2"], r2_retained=e9met["r2"], mse_new=m_h["mse"], mse_retained=e9met["mse"],
                     status="PASS" if d_h <= TOL["predictions_max_abs"] and dm_h <= TOL["metrics_max_abs"] and hp_same else "FAIL")]
    check("reproduction", "R1 E9 DEM7 reproduction from historical features (predictions, components, alphas, inner MSE, metrics)",
          rep_rows[0]["status"] == "PASS", f"max|dpred|={d_h:.3g} max|dmetric|={dm_h:.3g}", stop=True)
    check("reproduction", "historical DEM7 policy verified: PCA components tuned over [8..64] with 8 alphas (40 candidates), raw sex, unpenalized intercept",
          e9cfg["model"] == "DEM7" and len(e9cfg["candidate_grid"]) == 40 and dem.AGE_COLUMNS[7] == (1,)
          and list(dem.ALPHAS) == [0.01, 0.1, 1, 10, 100, 1000, 3000, 10000] and e9cfg["sex_coding"] == {"Female": 0, "Male": 1},
          "differs from the fixed-8 K_O2 policy; preserved for Experiment B")

    # ---------------------------------------------------------------- analysis roster
    if smoke:
        roster = sorted(sum([sorted(p for p in roster425 if C0["site"][p] == s)[:SMOKE] for s in ("HBNsiteCBIC", "HBNsiteRU")], []))
    else:
        roster = roster425
    n = len(roster)
    P = np.array([pos449[p] for p in roster])          # positions in 449 space
    sites = np.array([C0["site"][p] for p in roster])
    shim_any = Shim(ids449, y449, C0["outer"], {})
    splits449 = [(tr, va, inner) for (tr, va), inner in shim_any.splits(roster)]
    outer_of = {p: of[p] for p in roster}
    pd.DataFrame(dict(participant_id=roster, site=sites, outer_fold=[outer_of[p] for p in roster])).to_csv(
        DEST / "participant_roster.tsv", sep="\t", index=False)
    fm = C0["fold_manifest"]
    fm[fm.participant_id.isin(roster)].to_csv(DEST / "fold_manifest.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- images
    recs = {}
    for p in roster:
        d = json.loads(opened(mx.PROD / p / "processing_record.json", "production_record").read_text())
        recs[p] = dict(d["output_sha256"], positive=meta[p]["output"]["positive"]["sha256"],
                       negative=meta[p]["output"]["negative"]["sha256"], movie=d["output_sha256"]["movie_sd.nii.gz"])
        for k in ("shared_mask.nii.gz", "movie_sd.nii.gz"):
            opened(mx.PROD / p / k, "image")
        for e in ("positive", "negative"):
            opened(EMO / p / f"{e}_rms.nii.gz", "image_emotion")
    _W.update(affine=affine, ridx=ridx, ridx_d8=ridx_d8, lat_d8=lat_d8, n_verify=3)
    F = {(m, r): np.full((449, 126), np.nan) for m in MAPS for r in REPS}
    CNT = {(m, r): np.zeros((449, 63), np.int64) for m in MAPS for r in REPS}
    STATS = {r: np.full((2 * 449, 13), np.nan) for r in REPS}
    QS = {r: np.zeros((2 * 449, ci.N_QSUM), np.float32) for r in REPS}
    SRT = {r: [None] * (2 * 449) for r in REPS}
    flags, inv, example = [], [], None
    t_img = time.time()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for o in pool.imap_unordered(w_process, [(i, p, recs[p]) for i, p in enumerate(roster)], chunksize=2):
            if "error" in o:
                raise RuntimeError(f"image processing failed {o['pid']}:\n{o['error']}")
            q = pos449[o["pid"]]
            for (m, r), v in o["feats"].items():
                F[m, r][q], CNT[m, r][q] = v, o["counts"][m, r]
            for (m, r), v in o["stats"].items():
                row = 2 * q + (1 if m == "positive" else 0)
                STATS[r][row], QS[r][row], SRT[r][row] = v, o["qsum"][m, r], o["sorted"][m, r]
            flags.append(dict(participant_id=o["pid"], **o["flags"]))
            inv.append(dict(participant_id=o["pid"], n_mask=o["n_mask"], n_common=o["n_common"], n_d8=o["n_d8"]))
            if "example" in o:
                example = (o["pid"], o["example"])
            if len(inv) % 50 == 0:
                log(f"processed {len(inv)}/{n}")
    t_img = time.time() - t_img
    FL = pd.DataFrame(flags).set_index("participant_id").loc[roster]
    INV = pd.DataFrame(inv).set_index("participant_id").loc[roster]
    for col, area, text in [("sha_mask", "inputs", "shared-mask checksums = production records"),
                            ("sha_movie", "inputs", "Movie PSC-SD checksums = production records"),
                            ("sha_positive", "inputs", "Positive RMS map checksums = emotion production metadata"),
                            ("sha_negative", "inputs", "Negative RMS map checksums = emotion production metadata"),
                            ("geometry", "inputs", "original geometry 91x109x91, 2 mm, frozen affine (all maps)"),
                            ("movie_finite_positive_in_mask", "support", "Movie finite and positive within the shared mask"),
                            ("positive_finite_positive_in_mask", "support", "Positive map finite and positive within the shared mask"),
                            ("negative_finite_positive_in_mask", "support", "Negative map finite and positive within the shared mask"),
                            ("support_equals_shared_mask", "support", "common input support M* = shared mask (Stage 5B support applies unchanged)"),
                            ("common_support_identical_across_maps", "support", "common support C identical across Movie/Positive/Negative"),
                            ("d8_shape", "D8", "D8 lattice 23x28x23 for every map"),
                            ("d8_equals_g12_at_sampled_coordinates", "D8", "D8 = G12 exactly at retained sampled coordinates (all maps)")]:
        check(area, text, bool(FL[col].all()), f"{int(FL[col].sum())}/{n}", stop=True)
    v5 = FL["stage5b_derive_identical"].dropna()
    check("transforms", "exact Stage 5B transformations (msi.derive) for all three maps", len(v5) == min(3, n)
          and bool(v5.astype(bool).all()), f"{len(v5)} participants", stop=True)
    check("inputs", "no Rest map opened", not any("rest_sd" in o["path"] for o in OPENED), len(OPENED))
    log(f"image processing {t_img:.0f}s")

    # ---------------------------------------------------------------- map-derived G0 reproduction
    fd, same = 0.0, True
    for m, blk in (("movie", "S_M"), ("positive", "P"), ("negative", "N")):
        fd = max(fd, float(np.nanmax(np.abs(F[m, "G0"][P] - XH[blk][P]))))
        same &= np.array_equal(np.isnan(F[m, "G0"][P]), np.isnan(XH[blk][P])) and np.array_equal(CNT[m, "G0"][P], CH[blk][P])
    check("reproduction", "R2 map-derived G0 regional features (Movie, Positive, Negative) = historical features",
          fd <= TOL["features_max_abs"] and same, f"max|d|={fd:.3g}", stop=True)
    rep_rows.append(dict(step="R2_map_features", description="G0 Movie/Positive/Negative regional features recomputed from production maps",
                         n=n, max_abs_feature_difference=fd, status="PASS"))

    def xset(r, maps=("S_M", "P", "N")):
        src_ = {"S_M": "movie", "P": "positive", "N": "negative"}
        return {b: F[src_[b], r] for b in maps}

    t_b = time.time()
    if not smoke:
        pr3, sl3 = run_dem(Shim(ids449, y449, C0["outer"], xset("G0")), reg["E9"], age449, sex449, roster, 7)
        d3 = float(np.abs(pr3.predicted.to_numpy() - e9pred.predicted.to_numpy()).max())
        hp3 = sl3.components.tolist() == e9sel.components.tolist() and sl3.alpha.tolist() == e9sel.alpha.tolist()
        m3 = prior.metrics(pr3.observed, pr3.predicted)
        dm3 = max(abs(m3[k] - e9met[k]) for k in ("mse", "rmse", "mae", "r2", "pearson", "spearman"))
        rep_rows.append(dict(step="R3_map_predictions", description="E9 DEM7 refit from map-derived G0 features",
                             n=n, max_abs_prediction_difference=d3, max_abs_metric_difference=dm3, hyperparameters_identical=hp3,
                             selected=";".join(f"k{c}/a{a:g}" for c, a in zip(sl3.components, sl3.alpha)),
                             r2_new=m3["r2"], r2_retained=e9met["r2"], mse_new=m3["mse"], mse_retained=e9met["mse"],
                             status="PASS" if d3 <= TOL["predictions_max_abs"] and dm3 <= TOL["metrics_max_abs"] and hp3 else "FAIL"))
        check("reproduction", "R3 E9 DEM7 reproduction from production maps", rep_rows[-1]["status"] == "PASS",
              f"max|dpred|={d3:.3g}", stop=True)
    pd.DataFrame(rep_rows).to_csv(DEST / "historical_reproduction.tsv", sep="\t", index=False)

    # ================================================================ Experiment A
    t_a = time.time()
    ylab = np.tile([0, 1], 449)
    TECH = np.full((2 * 449, len(TECH_NAMES)), np.nan)
    for r_ in QC.itertuples():
        TECH[2 * pos449[r_.participant_id] + (1 if r_.map == "positive" else 0)] = [getattr(r_, c) for c in TECH_NAMES]
    FA = {}
    for r in REPS:
        X = np.full((2 * 449, 126), np.nan)
        X[0::2], X[1::2] = F["negative", r], F["positive", r]
        FA[r] = X
    G12a = FA["G12"].copy()
    G12a[np.isnan(FA["D8"])] = np.nan
    FA["G12|D8avail"] = G12a
    cache = {}

    def anat(r):
        def d(tr, te):
            key = ("anat", r, tr.tobytes(), te.tobytes())
            if key not in cache:
                a, b = prior.standardize(FA[r][rows(tr)], FA[r][rows(te)])
                x, z, rank = prior.project(a, b, 8)
                if rank < 8 or x.shape[1] != 8:
                    raise RuntimeError(f"A3 {r}: rank {rank}")
                sc = StandardScaler().fit(x)
                cache[key] = (sc.transform(x), sc.transform(z))
            return cache[key]
        return d

    def tab(blocks, r):
        def d(tr, te):
            key = ("tab", blocks, r, tr.tobytes(), te.tobytes())
            if key not in cache:
                rt, rv = rows(tr), rows(te)
                A, Bm = [], []
                if "tech" in blocks:
                    A.append(TECH[rt]); Bm.append(TECH[rv])
                if "stats" in blocks:
                    A.append(STATS[r][rt]); Bm.append(STATS[r][rv])
                    Htr, _ = ci.hist_features(SRT[r], QS[r], rt, rt)
                    Hte, _ = ci.hist_features(SRT[r], QS[r], rt, rv)
                    A.append(Htr); Bm.append(Hte)
                a, b, _ = ci.prep_tab(np.hstack(A), np.hstack(Bm))
                cache[key] = (a, b)
            return cache[key]
        return d

    def fusion(r):
        t_, a_ = tab(("tech", "stats"), r), anat(r)

        def d(tr, te):
            x1, z1 = t_(tr, te)
            x2, z2 = a_(tr, te)
            return np.hstack([x1, x2]), np.hstack([z1, z2])
        return d

    acfg = {"A1_technical": ("A1", "technical/annotation", "none", tab(("tech",), None))}
    for r in REPS:
        acfg[f"A2_nonspatial_{r}"] = ("A2", "nonspatial intensity", r, tab(("stats",), r))
        acfg[f"A3_anatomical_{r}"] = ("A3", "anatomical PCA(8) (primary)", r, anat(r))
        acfg[f"A4_fusion_{r}"] = ("A4", "technical + nonspatial + anatomical", r, fusion(r))
    acfg["A3_anatomical_G12|D8avail"] = ("A3", "anatomical PCA(8) diagnostic", "G12|D8avail", anat("G12|D8avail"))
    logits, asel = {}, []
    for cfg, (_, _, _, design) in acfg.items():
        logits[cfg], s = classify(design, ylab, splits449, cfg)
        asel += s
        mm = a_metrics(logits[cfg], P, sites)
        log(f"A {cfg:28s} paired={mm['paired_ordering_accuracy']:.4f} AUROC={mm['auroc']:.4f}")
    check("A", "two out-of-fold logits per participant per configuration, both maps in the same fold",
          all(np.isfinite(logits[c][rows(P)]).all() and np.isnan(np.delete(logits[c], rows(P))).all() for c in logits),
          f"{len(logits)} configurations")
    Cm = ci.boot_counts(sites, B, BOOT_SEED)
    S_ = Cm.sum(1).astype(float)
    corr = {c: paired(logits[c][rows(P)])[1] for c in logits}
    summ, ctrl = [], []
    for cfg, (code, lab, r, _) in acfg.items():
        mm = a_metrics(logits[cfg], P, sites)
        bt = Cm @ corr[cfg] / S_
        lo, hi = mx.boot_ci(bt, 0.05)
        site_m = {s: float(corr[cfg][sites == s].mean()) for s in ("HBNsiteCBIC", "HBNsiteRU")}
        sc = pd.DataFrame([x for x in asel if x["configuration"] == cfg])
        row = dict(configuration=cfg, feature_set=code, description=lab, representation=r, cohort=f"maxavail_{n}",
                   **mm, paired_accuracy_ci95_low=lo, paired_accuracy_ci95_high=hi,
                   paired_accuracy_CBIC=site_m["HBNsiteCBIC"], paired_accuracy_RU=site_m["HBNsiteRU"],
                   selected_C=",".join(f"{c:g}" for c in sc.C), all_converged=bool(sc.converged.all()),
                   pca_components=8 if code in ("A3", "A4") else 0,
                   anatomical_missing_fraction=float(np.isnan(FA[r][rows(P)]).mean()) if code in ("A3", "A4") else np.nan)
        (summ if code in ("A3",) else ctrl).append(row)
    ctrl.insert(0, dict(configuration="A0_chance", feature_set="A0", description="chance", representation="none",
                        paired_ordering_accuracy=0.5, auroc=0.5, balanced_accuracy_logit0=0.5, n_participants=n))
    SUMA, CTRL = pd.DataFrame(summ), pd.DataFrame(ctrl)
    SUMA.to_csv(DEST / "experiment_A/emotion_discrimination_summary.tsv", sep="\t", index=False)
    CTRL.to_csv(DEST / "experiment_A/emotion_discrimination_controls.tsv", sep="\t", index=False)
    pd.DataFrame(asel).to_csv(DEST / "experiment_A/hyperparameter_selection_A.tsv", sep="\t", index=False)
    a_oof = []
    for cfg in logits:
        for i, p in enumerate(roster):
            for m_, lab_, off in (("negative", 0, 0), ("positive", 1, 1)):
                a_oof.append((p, sites[i], of[p], cfg, m_, lab_, logits[cfg][2 * P[i] + off]))
    AO = pd.DataFrame(a_oof, columns=["participant_id", "site", "outer_fold", "configuration", "map", "label", "logit"])
    with gzip.open(DEST / "experiment_A/emotion_oof_predictions.tsv.gz", "wt") as fh:
        AO.to_csv(fh, sep="\t", index=False, float_format="%.17g")

    def acontrast(name, a, b, kind, m=None):
        d = corr[a] - corr[b]
        db = Cm @ d / S_
        lo, hi = mx.boot_ci(db, 0.05)
        row = dict(contrast=name, kind=kind, config_a=a, config_b=b, n=n, accuracy_a=float(corr[a].mean()),
                   accuracy_b=float(corr[b].mean()), difference=float(d.mean()), ci95_low=lo, ci95_high=hi,
                   bootstrap_replicates=B, bootstrap_seed=BOOT_SEED,
                   status="not established (95% CI includes 0)" if lo <= 0 <= hi else ("first higher" if lo > 0 else "second higher"))
        if m:
            alo, ahi = mx.boot_ci(db, 0.05 / m)
            row.update(adjustment=f"Bonferroni m={m}", adj_ci_low=alo, adj_ci_high=ahi,
                       adj_status="not established" if alo <= 0 <= ahi else "excludes 0")
        return row, db

    acon, aboot = [], {}
    row, aboot["principal"] = acontrast("PRINCIPAL A3 G12 - G0m", "A3_anatomical_G12", "A3_anatomical_G0m", "principal")
    acon.append(row)
    for a, b in PLAN["experiment_A"]["secondary_contrasts"]:
        row, aboot[a + b] = acontrast(f"A3 {a} - {b}", f"A3_anatomical_{a}", f"A3_anatomical_{b}", "secondary (exploratory)",
                                      m=len(PLAN["experiment_A"]["secondary_contrasts"]))
        acon.append(row)
    for nm, a, b in (("A3 D8 - G12: sampling component (D8 - G12|D8avail)", "A3_anatomical_D8", "A3_anatomical_G12|D8avail"),
                     ("A3 D8 - G12: regional-availability component (G12|D8avail - G12)", "A3_anatomical_G12|D8avail",
                      "A3_anatomical_G12")):
        acon.append(acontrast(nm, a, b, "decomposition diagnostic (nominal)")[0])
    for r in ("G0m", "G12"):
        acon.append(acontrast(f"A4 - A2 incremental anatomical utility at {r}", f"A4_fusion_{r}", f"A2_nonspatial_{r}",
                              "A4 incremental (secondary, nominal)")[0])
    ACON = pd.DataFrame(acon)
    ACON.to_csv(DEST / "experiment_A/emotion_discrimination_contrasts.tsv", sep="\t", index=False)

    # permutation test: G0m A3, full nested refit (PCA label-independent, reused from cache)
    obs = float(corr["A3_anatomical_G0m"].mean())
    rngp = np.random.default_rng(PERM_SEED)
    flips = rngp.random((N_PERM, 449)) < 0.5
    null = []
    t_p = time.time()
    for bperm in range(N_PERM):
        yb = ylab ^ np.repeat(flips[bperm], 2)
        zb, _ = classify(anat("G0m"), yb, splits449, "perm")
        zz = zb[rows(P)]
        ypos = yb[rows(P)][1::2] == 1
        mm_ = np.where(ypos, zz[1::2] - zz[0::2], zz[0::2] - zz[1::2])
        null.append(float(((mm_ > 0) + 0.5 * (mm_ == 0)).mean()))
    null = np.array(null)
    t_p = time.time() - t_p
    pval = (1 + int((null >= obs).sum())) / (N_PERM + 1)
    PERM = pd.DataFrame([dict(configuration="A3_anatomical_G0m", statistic="paired_ordering_accuracy", observed=obs,
                              n_permutations=N_PERM, seed=PERM_SEED, null_mean=null.mean(), null_sd=null.std(ddof=1),
                              null_q95=np.quantile(null, .95), null_max=null.max(), n_null_ge_observed=int((null >= obs).sum()),
                              p_value=pval, p_resolution=1 / (N_PERM + 1), runtime_s=t_p,
                              scheme="participant-level paired-label swap (p = 0.5), full nested refit with C selection on frozen folds; PCA label-independent")])
    PERM.to_csv(DEST / "experiment_A/emotion_permutation_results.tsv", sep="\t", index=False)
    g0 = SUMA.set_index("configuration").loc["A3_anatomical_G0m"]
    weak = not (pval < 0.05 and g0.paired_accuracy_ci95_low > 0.5)
    log(f"permutation p={pval:.4f} observed={obs:.4f} null mean={null.mean():.4f}; weak baseline={weak}")
    t_a = time.time() - t_a

    # ================================================================ Experiment B
    t_b = time.time()
    preds, bsel = {}, []
    sp, ss = run_dem(Shim(ids449, y449, C0["outer"], {}), None, age449, sex449, roster, 2)
    preds["sex_only"] = sp
    bsel += [dict(configuration="sex_only", **r_) for r_ in ss.to_dict("records")]
    for r in REPS + ["G12|D8avail"]:
        xs = xset("G12") if r == "G12|D8avail" else xset(r)
        if r == "G12|D8avail":
            xs = {k: v.copy() for k, v in xs.items()}
            for k, mname in (("S_M", "movie"), ("P", "positive"), ("N", "negative")):
                xs[k][np.isnan(F[mname, "D8"])] = np.nan
        sh = Shim(ids449, y449, C0["outer"], xs)
        cfgs = [("emotion_sex", reg["E9"])] + ([("movie_sex", reg["E0"])] if r != "G12|D8avail" else [])
        for nm, spec in cfgs:
            pr, sl = run_dem(sh, spec, age449, sex449, roster, 7)
            preds[f"{nm}_{r}"] = pr
            bsel += [dict(configuration=f"{nm}_{r}", **r_) for r_ in sl.to_dict("records")]
            mm = prior.metrics(pr.observed, pr.predicted)
            log(f"B {nm}_{r:12s} R2={mm['r2']:+.4f} MSE={mm['mse']:.4f} k={sl.components.tolist()} a={sl.alpha.tolist()}")
    t_b = time.time() - t_b
    yB = preds["sex_only"].observed.to_numpy()
    check("B", "identical participants/order/observed values across all Experiment B configurations",
          all(pr.participant_id.tolist() == roster and np.array_equal(pr.observed.to_numpy(), yB) for pr in preds.values()),
          f"{len(preds)} configurations")
    perf, rows_b = [], []
    for c, pr in preds.items():
        m = prior.metrics(pr.observed, pr.predicted)
        rb = mx.r2_boot(yB, pr.predicted.to_numpy(), Cm)
        lo, hi = mx.boot_ci(rb, 0.05)
        sc = [x for x in bsel if x["configuration"] == c]
        fam = c.rsplit("_", 1)[0] if c != "sex_only" else "sex_only"
        perf.append(dict(configuration=c, model=fam, representation=c[len(fam) + 1:] if c != "sex_only" else "none",
                         cohort=f"maxavail_{n}", **{k: m[k] for k in ("n", "r2", "mse", "rmse", "mae", "pearson", "spearman")},
                         r2_boot_ci95_low=lo, r2_boot_ci95_high=hi,
                         selected_components=",".join(str(x["components"]) for x in sc),
                         selected_alpha=",".join(f"{x['alpha']:g}" for x in sc),
                         eligible_candidates=",".join(str(x["eligible_candidates"]) for x in sc)))
        for i, r_ in enumerate(pr.itertuples()):
            rows_b.append((r_.participant_id, sites[i], r_.outer_fold, c, r_.observed, r_.predicted))
    PB = pd.DataFrame(perf)
    PB.to_csv(DEST / "experiment_B/externalizing_performance_summary.tsv", sep="\t", index=False)
    BO = pd.DataFrame(rows_b, columns=["participant_id", "site", "outer_fold", "configuration", "observed", "predicted"])
    with gzip.open(DEST / "experiment_B/externalizing_oof_predictions.tsv.gz", "wt") as fh:
        BO.to_csv(fh, sep="\t", index=False, float_format="%.17g")
    pd.DataFrame(bsel).to_csv(DEST / "experiment_B/hyperparameter_selection_B.tsv", sep="\t", index=False)
    e2 = {c: (pr.predicted.to_numpy() - yB) ** 2 for c, pr in preds.items()}
    main_pairs = [("emotion_sex_G12", "emotion_sex_G0m"), ("emotion_sex_D8", "emotion_sex_G0m")] + \
                 [(f"emotion_sex_{r}", f"movie_sex_{r}") for r in REPS]
    bcon = []
    for a, b in main_pairs:
        bcon.append(mx.contrast(f"{a} - {b}", a, b, e2, yB, Cm, "B", "main secondary clinical (exploratory)", m=len(main_pairs))[0])
    for nm, a, b in (("emotion_sex D8 - G12: sampling component", "emotion_sex_D8", "emotion_sex_G12|D8avail"),
                     ("emotion_sex D8 - G12: regional-availability component", "emotion_sex_G12|D8avail", "emotion_sex_G12")):
        bcon.append(mx.contrast(nm, a, b, e2, yB, Cm, "B", "decomposition diagnostic (nominal)")[0])
    BCON = pd.DataFrame(bcon)
    # The clinical helper labels its output with the earlier experiment's seed.
    BCON["bootstrap_seed"] = BOOT_SEED
    BCON.to_csv(DEST / "experiment_B/externalizing_paired_contrasts.tsv", sep="\t", index=False)
    inc = []
    for c in preds:
        if c == "sex_only" or c.endswith("D8avail"):
            continue
        row_, _ = mx.contrast(f"{c} - sex_only", c, "sex_only", e2, yB, Cm, "B", "incremental vs sex-only (nominal)")
        pi = PB.set_index("configuration")
        inc.append(dict(configuration=c, r2_sex_only=pi.loc["sex_only", "r2"], r2_combined=pi.loc[c, "r2"],
                        incremental_r2=pi.loc[c, "r2"] - pi.loc["sex_only", "r2"], delta_mse=row_["delta_mse"],
                        ci95_low=row_["ci95_low"], ci95_high=row_["ci95_high"], status=row_["status"],
                        note="combined R2 is not attributable to imaging alone"))
    INC = pd.DataFrame(inc)
    INC.to_csv(DEST / "experiment_B/externalizing_incremental_utility.tsv", sep="\t", index=False)
    pd.concat([pd.DataFrame(asel).assign(experiment="A"), pd.DataFrame(bsel).assign(experiment="B")]).to_csv(
        DEST / "hyperparameter_selection.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- inventory and coverage
    inv_rows, cov = [], []
    for r in REPS:
        valid = INV.n_mask if r == "G0" else (INV.n_d8 if r == "D8" else INV.n_common)
        inv_rows.append(dict(representation=r, family=FAMILY_OF[r], grid="23x28x23" if r == "D8" else "91x109x91",
                             full_grid_samples=int(np.prod(mx.SHAPE_D8 if r == "D8" else SHAPE)),
                             affine=json.dumps((aff_d8 if r == "D8" else affine).tolist()),
                             valid_samples_median=float(valid.median()), valid_samples_min=int(valid.min()),
                             support_rule="M* = shared mask (verified identical for all maps); C = M* AND kernel mass >= 0.5 at all six Stage 5B scales",
                             g0m_support_identical_to_stage5b=bool(FL.support_equals_shared_mask.all()),
                             **{f"anatomical_availability_{m}": float(np.isfinite(F[m, r][P][:, ::2]).mean()) for m in MAPS}))
        for m in MAPS:
            for k in range(63):
                av = np.isfinite(F[m, r][P, 2 * k])
                cov.append(dict(representation=r, map=m, region_index=k + 1, region=labels[k],
                                participants_available=int(av.sum()), fraction_available=float(av.mean()),
                                support_median=float(np.median(CNT[m, r][P, k]))))
    pd.DataFrame(inv_rows).to_csv(DEST / "representation_inventory.tsv", sep="\t", index=False)
    COV = pd.DataFrame(cov)
    COV.to_csv(DEST / "regional_feature_coverage.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- integrated summary
    s7 = pd.read_csv(opened(mx.S7B_SUMMARY, "stage7b"), sep="\t").set_index("representation")
    oo = pd.read_csv(opened(S5B / "out_of_fold_predictions.tsv.gz", "stage5b_oof"), sep="\t", dtype={"participant_id": str})
    oo = oo[(oo.classifier == "imaging_only") & (oo.variant == "selected")]
    integ = []
    sa = SUMA.set_index("representation")
    pb = PB.set_index("configuration")
    for r in REPS:
        g = oo[oo.representation == r].pivot(index="participant_id", columns="condition", values="logit")
        mm = g.movie - g.rest
        acc449 = float(((mm > 0) + 0.5 * (mm == 0)).mean())
        sub = mm.loc[roster]
        integ.append(dict(
            representation=r, family=FAMILY_OF[r], full_grid_samples=int(s7.loc[r, "full_grid_samples"]),
            valid_samples_median_425=float(next(x for x in inv_rows if x["representation"] == r)["valid_samples_median"]),
            anatomical_availability_positive_negative=float(np.isfinite(FA[r][rows(P)][:, ::2]).mean()),
            temporal_subset_agreement_389_signed_change=s7.loc[r, "within_signed_agreement"],
            amplitude_retention_389_signed_change=s7.loc[r, "signed_rms_retention"],
            between_person_variance_retention_389_signed_change=s7.loc[r, "between_person_variance_retention"],
            rest_movie_paired_accuracy_dev449_voxelPCA=s7.loc[r, "paired_accuracy_449"],
            rest_movie_paired_accuracy_dev449_recomputed=acc449,
            rest_movie_paired_accuracy_restricted_425_descriptive=float(((sub > 0) + 0.5 * (sub == 0)).mean()),
            rest_movie_locked_benchmark_121=s7.loc[r, "benchmark_paired_accuracy"],
            positive_negative_paired_accuracy_A3_425=sa.loc[r, "paired_ordering_accuracy"],
            positive_negative_auroc_A3_425=sa.loc[r, "auroc"],
            externalizing_r2_emotion_sex_425=pb.loc[f"emotion_sex_{r}", "r2"],
            externalizing_r2_movie_sex_425=pb.loc[f"movie_sex_{r}", "r2"],
            externalizing_mse_emotion_sex_425=pb.loc[f"emotion_sex_{r}", "mse"],
            note=("signed-change reliability/fidelity: 389; Rest-Movie: voxel-PCA logistic models trained on the 449 "
                  "(restricted-425 value descriptive, no refit); benchmark: locked within-HBN 121, not external validation; "
                  f"Positive-Negative: anatomical PCA(8) logistic, maxavail_{n}; externalizing: E9/E0 DEM7 Ridge, maxavail_{n}")))
    INTEG = pd.DataFrame(integ)
    INTEG.to_csv(DEST / "integrated_representation_summary.tsv", sep="\t", index=False)
    check("integrated", "Stage 5B OOF Rest-Movie paired accuracy (449) recomputed = Stage 7B value",
          np.allclose(INTEG.rest_movie_paired_accuracy_dev449_recomputed, INTEG.rest_movie_paired_accuracy_dev449_voxelPCA,
                      atol=1e-9), "6 representations")

    # ---------------------------------------------------------------- verification of training-only and metrics
    tr, va, _ = splits449[0]
    half = va[: len(va) // 2]
    ok = True
    for r in ("G0m", "G12", "D8"):
        x1, z1 = anat(r)(tr, va)
        x2, z2 = anat(r)(tr, half)
        ok &= np.allclose(x1, x2, atol=1e-10) and np.allclose(z1[: 2 * len(half)], z2, atol=1e-10)
        ok &= np.allclose(x1.mean(0), 0, atol=1e-8) and np.allclose(x1.std(0), 1, atol=1e-8)
        t1, u1 = tab(("tech", "stats"), r)(tr, va)
        t2, u2 = tab(("tech", "stats"), r)(tr, half)
        ok &= np.allclose(t1, t2) and np.allclose(u1[: 2 * len(half)], u2)
    check("training-only", "imputation, scaling, histogram edges, PCA and score standardization fitted on training participants only (held-out invariance)",
          ok, "A3/A2+A1 designs, outer fold 1")
    grouped = all(not (set(np.asarray(ids449)[tr_]) & set(np.asarray(ids449)[va_])) for tr_, va_, _ in splits449)
    check("A", "participant-grouped CV: both maps of a participant share one fold; no participant in train and test",
          grouped and all(len(set(rows(va_)) & set(rows(tr_))) == 0 for tr_, va_, _ in splits449), "5 outer folds")
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import roc_auc_score
    back = pd.read_csv(DEST / "experiment_A/emotion_oof_predictions.tsv.gz", sep="\t", float_precision="round_trip")
    worst = 0.0
    for c, g in back.groupby("configuration"):
        g = g.sort_values(["participant_id", "label"])
        z = g.logit.to_numpy()
        m_ = z[1::2] - z[0::2]
        acc = ((m_ > 0) + 0.5 * (m_ == 0)).mean()
        ref = (SUMA if c.startswith("A3") else CTRL).set_index("configuration").loc[c]
        worst = max(worst, abs(acc - ref.paired_ordering_accuracy), abs(roc_auc_score(g.label, z) - ref.auroc),
                    abs(np.logaddexp(0, -m_).mean() - ref.paired_ranking_loss))
    check("verification", "Experiment A metrics independently recalculated from saved logits", worst < 1e-12, f"max|d|={worst:.2e}")
    backb = pd.read_csv(DEST / "experiment_B/externalizing_oof_predictions.tsv.gz", sep="\t", float_precision="round_trip")
    worstb = 0.0
    for c, g in backb.groupby("configuration"):
        o, p_ = g.observed.to_numpy(), g.predicted.to_numpy()
        ref = PB.set_index("configuration").loc[c]
        vals = dict(r2=1 - np.sum((o - p_) ** 2) / np.sum((o - o.mean()) ** 2), mse=np.mean((o - p_) ** 2),
                    mae=np.mean(np.abs(o - p_)), pearson=pearsonr(o, p_)[0], spearman=spearmanr(o, p_)[0])
        worstb = max(worstb, max(abs(vals[k] - ref[k]) for k in vals))
    check("verification", "Experiment B metrics independently recalculated from saved predictions", worstb < 1e-10, f"max|d|={worstb:.2e}")
    d_rep = all(abs(np.mean((corr["A3_anatomical_G12"] - corr["A3_anatomical_G0m"])[np.repeat(np.arange(n), Cm[b])])
                    - aboot["principal"][b]) < 1e-12 for b in range(3))
    check("statistics", "bootstrap replicates rebuilt explicitly (site-stratified); permutation p recomputed",
          d_rep and pval == (1 + (null >= obs).sum()) / (N_PERM + 1)
          and all(int(Cm[b, sites == s].sum()) == int((sites == s).sum()) for b in range(50) for s in set(sites)),
          f"B={B}, seed {BOOT_SEED}; perms {N_PERM}, seed {PERM_SEED}")
    check("A", "identical model capacity (8 PCA components) and C grid across all A3/A4 configurations",
          all(r_["pca_components"] == 8 for r_ in summ) and pd.DataFrame(asel).C.isin(CS).all(), CS)
    check("B", "identical tuning policy across Experiment B imaging configurations (40 candidates where rank allows)",
          all(x["eligible_candidates"] == 40 or smoke for x in bsel if x["configuration"] != "sex_only")
          and all(x["eligible_candidates"] == 8 for x in bsel if x["configuration"] == "sex_only"), "40 (DEM7) / 8 (sex only)")

    # ---------------------------------------------------------------- figures
    fig_rows = figures(DEST, W, times, overlap_full, example, SUMA, CTRL, ACON, PB, BCON, INTEG, n, obs, null)
    with gzip.open(DEST / "figure_source_data.tsv.gz", "wt") as fh:
        pd.DataFrame(fig_rows).to_csv(fh, sep="\t", index=False)

    prot_after = {p_: sha(Path(p_)) for p_ in prot_before}
    check("protection", "no modification of historical artifacts (E9, retained scripts, emotion production, clinical experiment, Stage 7B, benchmark)",
          prot_after == prot_before, f"{len(prot_before)} files")
    bad = [o for o in OPENED if any(t in o["path"] for t in ("stage4_predictive_benchmark", "reserve", "rest_sd",
                                                            "locked_benchmark_v01/1", "benchmark_independence"))]
    check("protection", "no reserve, benchmark-subset or Rest-map file opened", not bad, f"{len(OPENED)} opened")
    check("protection", "no participant-level transformed image written",
          not any(f.suffix in (".nii", ".npy", ".npz") for f in DEST.rglob("*")), "result dir")
    pd.DataFrame(OPENED).groupby("kind").size().rename("files").reset_index().to_csv(DEST / "input_access_audit.tsv", sep="\t", index=False)
    runtime = time.time() - T0
    rss, rssc = (resource.getrusage(x).ru_maxrss / 1024 for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    V = pd.DataFrame(CHECKS)
    V.to_csv(DEST / "verification.tsv", sep="\t", index=False)
    write_report(DEST, dict(job=JOB, smoke=SMOKE, n=n, runtime=runtime, t_img=t_img, t_a=t_a, t_b=t_b, t_p=t_p, rss=rss,
                            rssc=rssc, code=code_sha, plan=plan_sha, weak=weak, pval=pval, obs=obs, null=null,
                            overlap=overlap_full, qc=QC),
                 rep_rows, SUMA, CTRL, ACON, PERM, PB, BCON, INC, INTEG, pd.DataFrame(inv_rows), V)
    rsha = sha(DEST / "report.md")
    outputs = {str(f.relative_to(DEST)): sha(f) for f in sorted(DEST.rglob("*")) if f.is_file()
               and f.name not in ("log.txt", "completion.json")}
    nf = int((V.status != "PASS").sum())
    ci.atomic_json(DEST / "completion.json", dict(
        status="COMPLETE" if nf == 0 else "COMPLETE_WITH_FAILURES", job=JOB, smoke=SMOKE, n=n, checks=len(V),
        passed=int((V.status == "PASS").sum()), failed=nf, runtime_s=round(runtime, 1), peak_rss_mb_main=round(rss, 1),
        implementation_sha256=code_sha, plan_sha256=plan_sha, config_sha256=sha(DEST / "config.json"),
        imported_modules_sha256=lib, report_sha256=rsha, outputs_sha256=outputs))
    log(f"DONE checks {len(V) - nf}/{len(V)} PASS; report sha {rsha}")


# ============================================================================ figures
def figures(dest, W, times, ov, example, SUMA, CTRL, ACON, PB, BCON, INTEG, n, obs, null):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
    POSC, NEGC = "#c0392b", "#2c6fbb"
    fdir = dest / "figures"
    src = []
    xs = np.arange(len(REPS))
    cohort = f"maxavail development cohort n = {n}"

    def save(fig, name):
        fig.savefig(fdir / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(fdir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    # Figure 1: methodology (stimulus annotation weights; schematic pipeline)
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.6), gridspec_kw=dict(height_ratios=[1.3, 1]))
    ax = axs[0]
    for e, c in (("positive", POSC), ("negative", NEGC)):
        w = W[e] / W[e].sum()
        ax.plot(times, w, color=c, lw=1.4, label=f"{e} annotation weight (normalized)")
        src += [dict(figure="figure1", series=e, x=t, value=v) for t, v in zip(times, w)]
    ax.set_xlabel("Movie time (s), frames 3–249 (TR 0.8 s)")
    ax.set_ylabel("W2 weight")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Figure 1. Emotion-weighted map construction (stimulus-derived; identical for all participants before censoring)\n"
                 f"EmoCodes 10 Hz annotations ⊛ W2 causal nonnegative normalized Phase 1 kernel, sampled at frame starts. "
                 f"Overlap coefficient {ov['overlap_coefficient']:.2f}, Pearson {ov['pearson']:+.2f}",
                 fontsize=8, loc="left")
    ax = axs[1]
    ax.axis("off")
    steps = ["Movie BOLD residuals\n(production censoring,\nnuisance model)", "Weighted RMS\nsqrt(Σ w r² / Σ w)",
             "Positive / Negative\nRMS maps", "G0, G0m, G4, G8,\nG12, D8 (Stage 5B)", "63-region mean/RMS\n→ PCA(8) → logistic"]
    for i, s in enumerate(steps):
        x0 = 0.01 + i * 0.2
        ax.add_patch(plt.Rectangle((x0, 0.25), 0.17, 0.55, fill=False, ec=MUTED, lw=1))
        ax.text(x0 + 0.085, 0.525, s, ha="center", va="center", fontsize=7)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x0 + 0.2, 0.525), xytext=(x0 + 0.17, 0.525), arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.text(0.01, 0.05, "Schematic. Labels reflect annotated stimulus content, not participants' experienced emotions or BOLD sign.",
            fontsize=7, color=MUTED)
    fig.tight_layout()
    save(fig, "figure1_methodology")

    # Figure 2: example maps
    if example is not None:
        pid, ex = example
        fig, axs = plt.subplots(2, len(REPS), figsize=(11, 4.2))
        for i, m in enumerate(("positive", "negative")):
            vals = np.concatenate([ex[m, r][np.isfinite(ex[m, r])] for r in REPS])
            lo, hi = np.percentile(vals, [2, 98])
            for j, r in enumerate(REPS):
                ax = axs[i, j]
                ax.imshow(np.rot90(ex[m, r]), cmap="viridis", vmin=lo, vmax=hi, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(r, fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{m} RMS", fontsize=8)
        fig.suptitle("Figure 2. Illustrative single development participant, axial z = 48 (D8: lattice plane 12). "
                     "Per-row shared colour scale (2nd–98th percentile). Not evidence about experienced emotion.",
                     fontsize=8, x=0.01, ha="left")
        fig.tight_layout()
        save(fig, "figure2_example_maps")

    # Figure 3: discrimination across scales
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(0.5, color=INK, lw=0.8)
    ax.text(len(REPS) - 0.35, 0.5, " chance 0.5", va="bottom", fontsize=7, color=MUTED)
    a1 = CTRL.set_index("configuration").loc["A1_technical"]
    ax.axhline(a1.paired_ordering_accuracy, color=MUTED, ls="--", lw=1)
    ax.text(len(REPS) - 0.4, a1.paired_ordering_accuracy, f" A1 technical/annotation ({a1.paired_ordering_accuracy:.3f})",
            va="bottom", fontsize=7, color=MUTED)
    for off, code, mk, lab in ((-0.22, "A2_nonspatial", "s", "A2 nonspatial"), (0, "A3_anatomical", "o", "A3 anatomical PCA(8) (primary)"),
                               (0.22, "A4_fusion", "^", "A4 technical+nonspatial+anatomical")):
        T = (SUMA if code.startswith("A3") else CTRL).set_index("configuration")
        for i, r in enumerate(REPS):
            x = T.loc[f"{code}_{r}"]
            ax.errorbar(i + off, x.paired_ordering_accuracy, yerr=[[x.paired_ordering_accuracy - x.paired_accuracy_ci95_low],
                        [x.paired_accuracy_ci95_high - x.paired_ordering_accuracy]], fmt=mk, color=COL[FAMILY_OF[r]],
                        ms=5 if code.startswith("A3") else 4, capsize=2, lw=1, alpha=1 if code.startswith("A3") else 0.6,
                        label=lab if i == 0 else None)
            src.append(dict(figure="figure3", series=code, representation=r, value=x.paired_ordering_accuracy,
                            ci_low=x.paired_accuracy_ci95_low, ci_high=x.paired_accuracy_ci95_high))
    ax.set_xticks(xs, REPS)
    ax.set_xlim(-0.5, len(REPS) + 0.6)
    ax.set_ylabel("Positive > Negative paired ordering accuracy\n(95% site-stratified bootstrap CI)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title(f"Figure 3. Emotion-associated map discrimination across spatial representations — {cohort}\n"
                 f"G0m permutation: observed {obs:.3f}, null mean {null.mean():.3f}, {len(null)} refitted permutations",
                 fontsize=8.5, loc="left")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    save(fig, "figure3_emotion_discrimination")

    # Figure 4: paired differences
    R = ACON[ACON.kind.isin(["principal", "secondary (exploratory)", "decomposition diagnostic (nominal)"])]
    fig, ax = plt.subplots(figsize=(6.6, 0.38 * len(R) + 1.2))
    for i, r in enumerate(R.itertuples()):
        yv = len(R) - 1 - i
        prim = r.kind == "principal"
        if isinstance(getattr(r, "adj_ci_low", None), float) and np.isfinite(r.adj_ci_low):
            ax.plot([r.adj_ci_low, r.adj_ci_high], [yv, yv], color="#6a4ce2", lw=0.8, alpha=0.45)
        ax.plot([r.ci95_low, r.ci95_high], [yv, yv], color=INK if prim else "#6a4ce2", lw=2.2 if prim else 1.5)
        ax.plot(r.difference, yv, "D" if prim else "o", color=INK if prim else "#6a4ce2", ms=6 if prim else 4.5)
        src.append(dict(figure="figure4", series=r.kind, representation=r.contrast, value=r.difference, ci_low=r.ci95_low,
                        ci_high=r.ci95_high))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(R)), R.contrast.tolist()[::-1], fontsize=7)
    ax.set_xlabel("Difference in paired ordering accuracy (first − second)\nthick: nominal 95% CI; thin faint: Bonferroni m=5 (secondary)")
    ax.set_title(f"Figure 4. Paired emotion-discrimination differences — A3 anatomical, {cohort}\n"
                 f"{B:,} site-stratified bootstrap replicates (seed {BOOT_SEED})", fontsize=8.5, loc="left")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    save(fig, "figure4_emotion_differences")

    # Figure 5: externalizing
    pb = PB.set_index("configuration")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.axhline(0, color=INK, lw=0.8)
    v = pb.loc["sex_only", "r2"]
    ax.axhline(v, color=MUTED, ls="--", lw=1)
    ax.text(len(REPS) - 0.35, v, f" sex only ({v:+.3f})", va="bottom", fontsize=7, color=MUTED)
    for i, r in enumerate(REPS):
        for off, nm, alpha, lab in ((-0.18, "movie_sex", 0.45, "Movie PSC-SD + sex (E0 DEM7)"),
                                    (0.18, "emotion_sex", 1.0, "Movie + Positive + Negative + sex (E9 DEM7)")):
            x = pb.loc[f"{nm}_{r}"]
            ax.bar(i + off, x.r2, 0.34, color=COL[FAMILY_OF[r]], alpha=alpha, label=lab if i == 0 else None,
                   hatch="///" if nm == "movie_sex" else None, edgecolor="white")
            ax.plot([i + off] * 2, [x.r2_boot_ci95_low, x.r2_boot_ci95_high], color=INK, lw=0.8)
            src.append(dict(figure="figure5", series=nm, representation=r, value=x.r2, ci_low=x.r2_boot_ci95_low,
                            ci_high=x.r2_boot_ci95_high))
    ax.set_xticks(xs, REPS)
    ax.set_xlim(-0.6, len(REPS) + 0.6)
    ax.set_ylabel("Externalizing pooled OOF R² (95% bootstrap CI)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title(f"Figure 5. Movie-only vs emotion-aware externalizing prediction — {cohort}\n"
                 "Historical DEM7 Ridge (PCA components and alpha tuned); combined R² not attributable to imaging alone",
                 fontsize=8.5, loc="left")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    save(fig, "figure5_externalizing")

    # Figure 6: integrated profile
    panels = [("temporal_subset_agreement_389_signed_change", "Temporal-subset agreement\n(signed change, n=389)"),
              ("between_person_variance_retention_389_signed_change", "Between-person variance\nretention (n=389)"),
              ("rest_movie_paired_accuracy_restricted_425_descriptive", "Rest vs Movie accuracy\n(Stage 5B OOF, 425 subset)"),
              ("rest_movie_locked_benchmark_121", "Rest vs Movie accuracy\n(locked HBN benchmark 121)"),
              ("positive_negative_paired_accuracy_A3_425", f"Positive vs Negative accuracy\n(anatomical PCA(8), n={n})"),
              ("externalizing_r2_emotion_sex_425", f"Externalizing R², E9 DEM7\n(n={n})"),
              ("anatomical_availability_positive_negative", "Regional feature\navailability"),
              ("valid_samples_median_425", "Valid spatial samples\n(median)")]
    fig, axs = plt.subplots(1, len(panels), figsize=(15, 2.9))
    I = INTEG.set_index("representation")
    for ax, (col, lab) in zip(axs, panels):
        for i, r in enumerate(REPS):
            ax.bar(i, I.loc[r, col], 0.7, color=COL[FAMILY_OF[r]])
            src.append(dict(figure="figure6", series=col, representation=r, value=I.loc[r, col]))
        if "accuracy" in col:
            ax.axhline(0.5, color=INK, lw=0.6, ls=":")
        if "r2" in col:
            ax.axhline(0, color=INK, lw=0.8)
        if "samples" in col:
            ax.set_yscale("log")
        ax.set_xticks(xs, REPS, fontsize=6.5, rotation=90)
        ax.set_title(lab, fontsize=7)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    fig.suptitle("Figure 6. Representation profile across endpoints. Different cohorts, image definitions, feature families and "
                 "models per panel; descriptive only (no cross-representation correlation, no causal inference).",
                 fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "figure6_integrated_profile")
    return src


# ============================================================================ report
def write_report(dest, R, rep_rows, SUMA, CTRL, ACON, PERM, PB, BCON, INC, INTEG, INVT, V):
    L = []
    w = L.append
    w(f"# Multiscale emotion-associated information preservation (emotion_preservation_exp, job {R['job']})\n")
    w(("**SMOKE TEST — non-authoritative.** " if R["smoke"] else "") +
      "Final bounded exploratory extension; analysis plan fixed before execution (`config/analysis_plan.json`). "
      "Development maximum-availability cohort only; no reserve access; not external validation. Positive/Negative denote "
      "stimulus-annotation weighting (EmoCodes, The Present), not participants' experienced emotions or BOLD sign.\n")
    w("## 1. Historical E9 / DEM7 reproduction (job 9031106)\n")
    w("Verified DEM7 policy (differs from the fixed-8 K_O2 policy): S_M + P + N regional mean/RMS (378) → training median "
      "imputation + scaling → full-SVD PCA with components tuned over [8, 16, 24, 32, 64] (≤ training rank) jointly with "
      "alpha ∈ [0.01 … 10000] (8 values; 40 candidates) → Ridge on [unstandardized PCA scores, raw sex (Female 0, Male 1)] "
      "with unpenalized intercept (SVD ridge path); pooled inner squared error, earliest candidate on ties; outer refit at the "
      "selected width. Experiment B preserves this policy unchanged.\n")
    w("| step | description | max abs diff | hyperparameters | status |\n|---|---|---|---|---|")
    for r in rep_rows:
        d = r.get("max_abs_prediction_difference", r.get("max_abs_feature_difference"))
        w(f"| {r['step']} | {r['description']} | {d:.3g} | {r.get('selected', '—')} | {r['status']} |")
    w(f"\n## 2. Cohort, folds, annotation provenance\n")
    qc = R["qc"]
    w(f"maxavail cohort n = {R['n']} (roster SHA-256 62a610eb…3679 = E9 config); frozen 449 folds restricted (outer sizes "
      "87/86/89/84/79); externalizing values equal the retained E9 observed column. W2 weights recomputed from the 10 Hz "
      "EmoCodes CSV equal the production hashes; per-participant ESS, retained weight, episode count and maximum episode "
      "share recomputed from weights + individual censoring equal production metadata; all maps meet ESS ≥ 30, retained "
      f"weight ≥ 0.8, ≥ 3 episodes, maximum share ≤ 0.5 (minimum ESS: positive {qc[qc['map'] == 'positive'].kish_ess.min():.1f}, "
      f"negative {qc[qc['map'] == 'negative'].kish_ess.min():.1f}). Positive/Negative temporal overlap (full grid, normalized "
      f"weights): overlap coefficient {R['overlap']['overlap_coefficient']:.3f}, cosine {R['overlap']['cosine']:.3f}, Pearson "
      f"{R['overlap']['pearson']:+.3f}; weighted centroids {R['overlap']['positive_centroid_s']:.1f} s (positive) vs "
      f"{R['overlap']['negative_centroid_s']:.1f} s (negative). Participant-level overlap coefficient median "
      f"{qc.pos_neg_overlap_coefficient.median():.3f}.\n")
    w("Support: Movie, Positive and Negative maps are finite and positive on exactly the shared production mask for every "
      "participant, so the common input support equals the shared mask and G0m/C is identical to the Stage 5B support.\n")
    w("## 3. Experiment A — emotion-associated discrimination (primary)\n")
    w("| configuration | paired ordering accuracy | 95% CI | ranking loss | AUROC | balanced acc. (logit 0) | CBIC | RU | C (folds) |\n"
      "|---|---|---|---|---|---|---|---|---|")
    for T in (SUMA, CTRL[CTRL.configuration != "A0_chance"]):
        for r in T.itertuples():
            w(f"| {r.configuration.replace('|', '/')} | {r.paired_ordering_accuracy:.4f} | {r.paired_accuracy_ci95_low:.4f}–"
              f"{r.paired_accuracy_ci95_high:.4f} | {r.paired_ranking_loss:.4f} | {r.auroc:.4f} | {r.balanced_accuracy_logit0:.4f} | "
              f"{r.paired_accuracy_CBIC:.3f} | {r.paired_accuracy_RU:.3f} | {r.selected_C} |")
    w("\nA0 chance = 0.5. Paired ordering compares the two maps of the same participant; AUROC/balanced accuracy treat images "
      "independently.\n")
    p = PERM.iloc[0]
    w(f"**G0m baseline permutation test** (A3, {int(p.n_permutations)} participant-level paired-label swaps, full nested refit, "
      f"seed {int(p.seed)}): observed {p.observed:.4f}, null mean {p.null_mean:.4f} (SD {p.null_sd:.4f}, max {p.null_max:.4f}), "
      f"p = {p.p_value:.4f} (resolution {p.p_resolution:.4f}). Baseline classed **{'weak' if R['weak'] else 'above chance'}** "
      "under the prespecified rule.\n")
    w("| contrast | difference | nominal 95% CI | adjusted CI | status |\n|---|---|---|---|---|")
    for r in ACON.itertuples():
        adj = (f"{r.adj_ci_low:+.4f} to {r.adj_ci_high:+.4f} ({r.adjustment})" if isinstance(getattr(r, "adj_ci_low", None), float)
               and np.isfinite(r.adj_ci_low) else "—")
        w(f"| {r.contrast.replace('|', '/')} | {r.difference:+.4f} | {r.ci95_low:+.4f} to {r.ci95_high:+.4f} | {adj} | {r.status} |")
    w("\n## 4. Experiment B — externalizing (secondary)\n")
    w("| configuration | R² | 95% CI | MSE | RMSE | MAE | Pearson | Spearman | components | alpha |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in PB.itertuples():
        w(f"| {r.configuration.replace('|', '/')} | {r.r2:+.4f} | {r.r2_boot_ci95_low:+.4f} to {r.r2_boot_ci95_high:+.4f} | {r.mse:.4f} | "
          f"{r.rmse:.4f} | {r.mae:.4f} | {r.pearson:+.3f} | {r.spearman:+.3f} | {r.selected_components} | {r.selected_alpha} |")
    w("\n| contrast | ΔMSE | nominal 95% CI | adjusted CI | status |\n|---|---|---|---|---|")
    for r in BCON.itertuples():
        adj = (f"{r.adj_ci_low:+.4f} to {r.adj_ci_high:+.4f} ({r.adjustment})" if isinstance(getattr(r, "adj_ci_low", None), float)
               and np.isfinite(r.adj_ci_low) else "—")
        w(f"| {r.contrast.replace('|', '/')} | {r.delta_mse:+.5f} | {r.ci95_low:+.5f} to {r.ci95_high:+.5f} | {adj} | {r.status} |")
    w("\nIncremental utility over sex only (nominal):\n")
    w("| configuration | R² sex only | R² combined | ΔR² | ΔMSE (95% CI) | status |\n|---|---|---|---|---|---|")
    for r in INC.itertuples():
        w(f"| {r.configuration} | {r.r2_sex_only:+.4f} | {r.r2_combined:+.4f} | {r.incremental_r2:+.4f} | "
          f"{r.delta_mse:+.5f} ({r.ci95_low:+.5f} to {r.ci95_high:+.5f}) | {r.status} |")
    w("\nCombined R² is not attributable to imaging alone. An inconclusive clinical comparison does not demonstrate preservation or loss "
      "of clinically relevant information.\n")
    w("## 5. Integrated representation summary (descriptive)\n")
    w("| rep | valid samples | regional availability (P/N) | agreement 389 | between-person var. 389 | Rest/Movie dev 449 | "
      "Rest/Movie 425 (descr.) | benchmark 121 | Pos/Neg acc. | ext. R² E9 | ext. R² E0 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in INTEG.itertuples():
        w(f"| {r.representation} | {r.valid_samples_median_425:,.0f} | {r.anatomical_availability_positive_negative:.3f} | "
          f"{r.temporal_subset_agreement_389_signed_change:.3f} | {r.between_person_variance_retention_389_signed_change:.3f} | "
          f"{r.rest_movie_paired_accuracy_dev449_voxelPCA:.3f} | {r.rest_movie_paired_accuracy_restricted_425_descriptive:.3f} | "
          f"{r.rest_movie_locked_benchmark_121:.3f} | {r.positive_negative_paired_accuracy_A3_425:.3f} | "
          f"{r.externalizing_r2_emotion_sex_425:+.4f} | {r.externalizing_r2_movie_sex_425:+.4f} |")
    w("\nEndpoints differ in cohort (389 / 449 / 121 / 425), image definition (signed change, Rest vs Movie PSC-SD, emotion-weighted "
      "RMS), feature family (voxel PCA vs anatomical) and model. Differences between Rest–Movie and Positive–Negative accuracy are not a "
      "controlled task interaction and do not indicate distinct neural mechanisms.\n")
    w("## 6. Limitations\n")
    for t in ["All participants watched the same movie: generalization across participants is not generalization across movies.",
              "Positive/Negative weights are deterministic stimulus annotations; discrimination can reflect visual, auditory, narrative, "
              "temporal-position, motion, annotation-weighting and overlapping-HRF differences. A1 shows how distinguishable the temporal "
              "designs are by construction; no control removes these confounds.",
              "Labels are not verified emotional states; no emotion specificity is claimed.",
              "Development cohort only (maxavail 425 ⊂ the 449 used throughout); bootstrap intervals are conditional on fitted CV models.",
              "A3 uses PCA(8) + logistic regression; the Stage 5A anatomical configuration (A4 there) used logistic regression on the 126 "
              "features without PCA (plan-specified difference).",
              "D8 regional eligibility (≥3 sampled points, ≥50% lattice coverage) reduces regional availability; decomposition diagnostic only.",
              "Weighted motion measures were not previously recorded and were not derived (no raw-data reprocessing).",
              "The production preprocessing policy carries the label PROPOSED_NOT_PRODUCTION_APPROVED (Stage 7B L26)."]:
        w(f"- {t}")
    w("\n## 7. Execution and verification\n")
    w(f"Job {R['job']}; runtime {R['runtime']:.0f} s (images {R['t_img']:.0f} s, Experiment A {R['t_a']:.0f} s incl. permutations "
      f"{R['t_p']:.0f} s, Experiment B {R['t_b']:.0f} s); peak RSS main {R['rss']:.0f} MB (Slurm MaxRSS authoritative). "
      f"Implementation SHA-256 {R['code']}; plan SHA-256 {R['plan']}. {int((V.status == 'PASS').sum())}/{len(V)} checks PASS.\n")
    w("| area | check | status | value |\n|---|---|---|---|")
    for r in V.itertuples():
        w(f"| {r.area} | {r.check} | {r.status} | {str(r.value).replace('|', '/')} |")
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
# Bounded smoke test (20 participants per site; non-authoritative; writes .../emotion_preservation_exp_smoke/<JOB>):
#   sbatch --export=ALL,ROOT=/scratch/taosif/HBN_FMRI,EXPERIMENT_NAME=emotion_preservation_exp,SMOKE=20 --time=00:30:00 /scratch/taosif/HBN_FMRI/models/multiscale_emotion/scripts/multiscale_emotion.slurm
#
# Full experiment (425 participants; authoritative; writes .../emotion_preservation_exp/<JOB>):
#   sbatch --export=ALL,ROOT=/scratch/taosif/HBN_FMRI,EXPERIMENT_NAME=emotion_preservation_exp /scratch/taosif/HBN_FMRI/models/multiscale_emotion/scripts/multiscale_emotion.slurm
# ---------------------------------------------------------------------------------------------------------------
