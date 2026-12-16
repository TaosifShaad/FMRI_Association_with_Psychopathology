#!/usr/bin/env python3
"""Stage 7A - Integrated development-cohort evaluation and methodological freeze (result-level integration only).

Also writes the final Stage 4 spatial-information consolidation (same Slurm job identifier).

What this program does
  * Reads ONLY completed, authoritative result tables (Stages 1-6 and the atlas-orientation correction), records
    their paths and SHA-256 checksums, and verifies completion status. Source directories are never written.
  * Builds cohort accounting from roster files and ID lists (metadata only; the 425 emotion-aware cohort is
    reconstructed by file-existence tests, no image is opened).
  * Integrates reliability, spatial fidelity, condition information, individual-difference preservation,
    compactness and clinical utility as SEPARATE dimensions. No composite score is formed.
  * Independently recalculates paired ordering accuracies from saved out-of-fold / cross-site predictions and
    re-checks the Stage 5B noninferiority classifications with an independent bootstrap stream (verification only;
    not a new confirmatory test).
  * Writes a PROPOSED locked benchmark protocol and methodology freeze (awaiting user approval).

What this program never does
  * read benchmark-reserve recordings, images, features or outcomes; read psychopathology outcomes or clinical
    predictions; refit any classifier or clinical model; generate representations; touch raw fMRI.
"""
import gzip
import hashlib
import json
import os
import platform
import re
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

T0 = time.time()
ROOT = Path(os.environ.get("ROOT", "/scratch/taosif/HBN_FMRI"))
A = ROOT / "analysis/multiscale_information_preservation"
JOB = os.environ.get("SLURM_JOB_ID", "local")
SMOKE = os.environ.get("SMOKE", "0") not in ("", "0")
DEST7 = Path(os.environ.get("DEST7", A / "stage_7_integrated_evaluation/results/integrated_development_evaluation_v01" / JOB))
DEST4 = Path(os.environ.get("DEST4", A / "stage_4_spatial_information/results/spatial_information_consolidation_v01" / JOB))
N_BOOT_CHECK = 2000 if SMOKE else 20000
SEED_CHECK = 7202612  # independent verification stream (deliberately NOT the Stage 5B seed)
MARGIN = 0.03
PROPOSED = "PROPOSED — AWAITING USER APPROVAL"
REPS8 = ["G0", "G0m", "G4", "G8", "G12", "D8", "F", "M"]
REPS13 = ["G0", "G0m", "G2", "G4", "G6", "G8", "G9", "G12", "D4", "D6", "D8", "F", "M"]

# ---------------------------------------------------------------------------------------------------------------
# source registry and read logging
# ---------------------------------------------------------------------------------------------------------------
S2B = "stage_2_reliability/results/multiscale_reliability_confirmation_v01/9868863"
S5B = "stage_5_condition_information/results/multiscale_condition_information_v01/9852405"
COR = "stage_5_condition_information/results/atlas_orientation_correction_v01/9894342"
S5A = "stage_5_condition_information/results/condition_information_baseline_v01/9360273"
H4 = "stage_4_spatial_information/results/consolidated_9335499_9335500_9335501"
S3D = "stage_3_normalization/results/reconfiguration_diagnostics_v01/9335500"
S3N = "stage_3_normalization/results/normalization_robustness_v01/9335501"
S2A = "stage_2_reliability/results/reconfiguration_feasibility_v01/9335499"
S1 = "stage_1_representation_audit/results/audit_9335499"
S6 = "stage_6_clinical_information/results"
ISC_PLAN = ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/plan.json"
SPLIT = ROOT / "metadata/stage4_predictive_benchmark_v01.json"
EMO = ROOT / "processed/emotion_aware/w2_rms_v01"

C60 = "historical methodological 60"
C389 = "confirmation 389 (development, nonoverlapping with 60)"
C449 = "development 449"
# id: (stage, experiment, job, relative path, role, supersession, cohort, limitations)
SRC = {
    "REPRO_MANIFEST": ("1-4", "reproduction", "9335499/9335500/9335501/9339796", "reproduction_manifest.json",
                       "resolves authoritative Stage 1-4 reproduction jobs", "authoritative", C60,
                       "computational reproduction of historical work; not independent validation"),
    "COHORTS": ("config", "cohorts", "-", "config/cohorts.json", "frozen cohort definitions", "authoritative",
                "all", "metadata only"),
    "ROSTER60": ("config", "cohorts", "-", "config/methodological_roster_60.tsv", "60 roster (ids/site only read)",
                 "authoritative", C60, "historical exploratory cohort"),
    "ROSTER449": ("config", "cohorts", "-", "config/development_cohort_449.tsv", "449 roster", "authoritative",
                  C449, "development cohort; used for all model selection"),
    "ROSTER389": ("config", "cohorts", "-", "config/confirmation_cohort_389.tsv", "389 roster", "authoritative",
                  C389, "subset of the development cohort; not untouched"),
    "FOLDS449": ("config", "cohorts", "-", "config/development_folds_449.tsv", "outer/inner folds", "authoritative",
                 C449, "frozen before Stage 5A"),
    "SPLIT_JSON": ("metadata", "benchmark split", "-", str(SPLIT), "reserve/development ID lists only (no outcomes read)",
                   "authoritative", "reserve 121 (ids only)", "phenotype hash fields are not opened"),
    "ISC_PLAN": ("metadata", "ISC plan", "7793951", str(ISC_PLAN), "ISC-admitted reserve ID list (group/eligible only)",
                 "authoritative", "ISC reserve 108 (ids only)", "image paths inside plan are never opened"),
    "S1_COMPLETION": ("1", "representation audit", "9335499", f"{S1}/completion.json", "Stage 1 completion",
                      "authoritative", C60, "60 participants"),
    "S2A_DECISION": ("2A", "reconfiguration_feasibility_v01", "9335499", f"{S2A}/feasibility_decision.json",
                     "historical reliability decision (Category C)", "authoritative (historical)", C60,
                     "60 participants; normalization differs from production PSC-SD"),
    "S3D_DECISION": ("3", "reconfiguration_diagnostics_v01", "9335500", f"{S3D}/diagnostic_decision.json",
                     "diagnostic contrasts C1-C6 (Category A)", "authoritative (historical)", C60, "60 participants"),
    "S3D_PAIRED": ("3", "reconfiguration_diagnostics_v01", "9335500", f"{S3D}/paired_diagnostic_comparisons.tsv",
                   "C1-C6 definitions and estimates", "authoritative (historical)", C60, "60 participants"),
    "S3D_EXTREME": ("3", "reconfiguration_diagnostics_v01", "9335500", f"{S3D}/extreme_voxel_influence.tsv",
                    "extreme-voxel covariance share", "authoritative (historical)", C60, "60 participants"),
    "S3N_DECISION": ("3", "normalization_robustness_v01", "9335501", f"{S3N}/normalization_decision.json",
                     "normalization outcome C", "authoritative (historical)", C60, "60 participants"),
    "S3N_CONTRASTS": ("3", "normalization_robustness_v01", "9335501", f"{S3N}/real_data_primary_contrasts.tsv",
                      "R1-R6 normalization contrasts", "authoritative (historical)", C60,
                      "R1 is a shared-preprocessing reference, not independent reliability"),
    "H4_SCALE": ("4", "consolidated_9335499_9335500_9335501", "9339796", f"{H4}/scale_reliability_by_normalization.tsv",
                 "60-participant scale behaviour (FWHM 0-8)", "authoritative (historical)", C60,
                 "N1 shared full-recording denominator; distributed subsets"),
    "H4_COMPONENTS": ("4", "consolidated_9335499_9335500_9335501", "9339796", f"{H4}/fine_scale_components.tsv",
                      "60-participant fine-scale components", "authoritative (historical)", C60, "60 participants"),
    "H4_BOUNDARY": ("4", "consolidated_9335499_9335500_9335501", "9339796", f"{H4}/boundary_baseline_associations.tsv",
                    "60-participant boundary/baseline strata", "authoritative (historical)", C60, "60 participants"),
    "S2B_COMPLETION": ("2B", "multiscale_reliability_confirmation_v01", "9868863 (+resume 9874000)",
                       f"{S2B}/completion.json", "Stage 2B completion", "authoritative", C389, "within-session split-half"),
    "S2B_RESUME_LOG": ("2B", "multiscale_reliability_confirmation_v01", "9874000", f"{S2B}/log_resume_9874000.txt",
                       "authoritative resume (tie handling, G0 vs G0m fixes)", "authoritative", C389, "-"),
    "S2B_INTEGRATION": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/integration_ready_summary.tsv",
                        "integration-ready per-representation endpoints", "authoritative", C389,
                        "within-session split-half; not test-retest"),
    "S2B_MATCHED": ("2B", "multiscale_reliability_confirmation_v01", "9868863",
                    f"{S2B}/matched_cohort_condition_performance.tsv", "matched-389 and 449 discrimination",
                    "authoritative", f"{C389}; {C449}", "out-of-fold development predictions"),
    "S2B_HIST": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/historical_cohort_comparison.tsv",
                 "60 vs 389 comparison", "authoritative", f"{C60}; {C389}", "descriptive"),
    "S2B_G0NI": ("2B", "multiscale_reliability_confirmation_v01", "9868863",
                 f"{S2B}/full_mask_noninferiority_sensitivity.tsv", "secondary noninferiority vs G0", "authoritative",
                 C449, "secondary only"),
    "S2B_CONTRASTS": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/primary_reliability_contrasts.tsv",
                      "families A-E (primary), H (continuity)", "authoritative", C389, "within-session"),
    "S2B_OPPOSITE": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/opposite_subset_fidelity.tsv",
                     "opposite-subset fidelity", "authoritative", C389, "fidelity is not biological ground truth"),
    "S2B_AMPLITUDE": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/amplitude_retention.tsv",
                      "amplitude retention", "authoritative", C389, "relative amplitude, not additive fractions"),
    "S2B_BETWEEN": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/between_participant_variance.tsv",
                    "between-person / error variance", "authoritative", C389, "-"),
    "S2B_IDENT": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/participant_identification.tsv",
                  "participant identification", "authoritative", C389, "ceiling; not trait evidence"),
    "S2B_TECH": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/technical_associations.tsv",
                 "technical (motion) associations", "authoritative", C389, "observational"),
    "S2B_REPORT": ("2B", "multiscale_reliability_confirmation_v01", "9868863", f"{S2B}/report.md",
                   "boundary/baseline strata (section 17 markdown table)", "authoritative", C389, "parsed from markdown"),
    "S5B_COMPLETION": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/completion.json",
                       "Stage 5B completion", "authoritative (regional fidelity columns superseded)", C449, "-"),
    "S5B_CONFIG": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/config.json", "Stage 5B configuration",
                   "authoritative", C449, "-"),
    "S5B_NI": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/primary_noninferiority.tsv",
               "primary noninferiority NI1-NI9 vs G0m", "authoritative", C449, "noninferiority is not equivalence"),
    "S5B_FS": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/filtering_vs_sampling_contrasts.tsv",
               "filtering vs sampling", "authoritative", C449, "exact equality at sampled coordinates"),
    "S5B_COMP": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/spatial_component_contrasts.tsv",
                 "component contrasts SC1-SC6", "authoritative", C449, "B duplicates G8"),
    "S5B_COMPRESSION": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/compression_summary.tsv",
                        "compactness", "authoritative", C449, "spatial samples, not file size"),
    "S5B_GEOMETRY": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/spatial_geometry.tsv",
                     "geometry, affines", "authoritative", "-", "-"),
    "S5B_FIDELITY": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/image_fidelity_summary.tsv",
                     "nonregional image fidelity (regional columns NOT used)", "partially superseded (regional columns)",
                     C449, "fidelity is not biological ground truth"),
    "S5B_XROBUST": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/cross_site_robustness.tsv",
                    "cross-site robustness", "authoritative", C449, "descriptive criterion only"),
    "S5B_XMETRICS": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/cross_site_metrics.tsv",
                     "cross-site metrics (A5A_* rows NOT used)", "partially superseded (A5A_A4/A5A_A8 rows)", C449, "-"),
    "S5B_FIXED": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/fixed_capacity_sensitivity.tsv",
                  "fixed k64/C10 sensitivity", "authoritative", C449, "-"),
    "S5B_SELECTED": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/selected_hyperparameters.tsv",
                     "selected hyperparameters", "authoritative", C449, "-"),
    "S5B_PERF": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/performance_summary.tsv",
                 "performance (A5A_* rows NOT used)", "partially superseded (A5A rows)", C449, "-"),
    "S5B_DECOMP": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/decomposition_verification.tsv",
                   "F+M+B reconstruction identity", "authoritative", C449, "-"),
    "S5B_CANDIDATE": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/candidate_selection.json",
                      "mechanical candidate selection", "authoritative", C449, "-"),
    "S5B_MARGIN": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/noninferiority_margin_sensitivity.tsv",
                   "margin sensitivity", "authoritative", C449, "sensitivity only"),
    "S5B_OOF": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/out_of_fold_predictions.tsv.gz",
                "out-of-fold logits (recalculation)", "authoritative", C449, "-"),
    "S5B_XPRED": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/cross_site_predictions.tsv.gz",
                  "cross-site logits (recalculation)", "authoritative", C449, "-"),
    "S5A_COMPLETION": ("5A", "condition_information_baseline_v01", "9360273", f"{S5A}/completion.json",
                       "original Stage 5A completion", "superseded for A2/A4/A6/A8/C2-C5/permutation (see 9894342)",
                       C449, "historical values appear only in the correction table"),
    "S5A_ADDENDUM": ("5A", "condition_information_baseline_v01", "9360273", f"{S5A}/independent_audit_addendum.md",
                     "independent audit addendum", "authoritative (audit)", C449, "-"),
    "COR_MANIFEST": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342",
                     f"{COR}/authoritative_results_manifest.json", "authoritative-results manifest", "authoritative",
                     C449, "-"),
    "COR_COMPLETION": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342", f"{COR}/completion.json",
                       "correction completion", "authoritative", C449, "-"),
    "COR_PERF": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342", f"{COR}/corrected_performance_summary.tsv",
                 "corrected Stage 5A performance", "authoritative", C449, "-"),
    "COR_CONTRASTS": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342",
                      f"{COR}/corrected_primary_contrasts.tsv", "corrected C1-C6", "authoritative", C449, "-"),
    "COR_XSITE": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342", f"{COR}/corrected_cross_site_metrics.tsv",
                  "corrected cross-site", "authoritative", C449, "-"),
    "COR_REGFID": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342", f"{COR}/corrected_regional_fidelity.tsv",
                   "corrected regional fidelity (replaces 5B regional columns)", "authoritative", C449, "-"),
    "COR_PERM": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342", f"{COR}/corrected_permutation_null.tsv",
                 "corrected A4 permutation null", "authoritative", C449, "200 permutations"),
    "COR_SHUFFLE": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342",
                    f"{COR}/corrected_shuffle_control_comparison.tsv", "shuffle strata", "authoritative", C449, "-"),
    "COR_HYPER": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342",
                  f"{COR}/corrected_selected_hyperparameters.tsv", "corrected hyperparameters", "authoritative", C449, "-"),
    "COR_HIST": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342", f"{COR}/historical_vs_corrected_metrics.tsv",
                 "original vs corrected values (correction table only)", "authoritative", C449, "-"),
    "COR_OOF": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342",
                f"{COR}/corrected_out_of_fold_predictions.tsv.gz", "corrected 5A logits (recalculation)", "authoritative",
                C449, "-"),
    "COR_XPRED": ("5A/5B correction", "atlas_orientation_correction_v01", "9894342",
                  f"{COR}/corrected_cross_site_predictions.tsv.gz", "corrected 5A cross-site logits", "authoritative",
                  C449, "-"),
    "S6_RESULTS": ("6", "clinical_information", "retained", f"{S6}/clinical_results.tsv",
                   "9 retained clinical model metrics (no outcomes/predictions read)", "authoritative", "449 / 425",
                   "not a controlled scale comparison"),
    "S6_MANIFEST": ("6", "clinical_information", "retained", f"{S6}/clinical_manifest.json", "clinical manifest",
                    "authoritative", "449 / 425", "-"),
    "FIG_S5B_EXAMPLES": ("5B", "multiscale_condition_information_v01", "9852405", f"{S5B}/figures/fig6_examples.png",
                         "existing representation illustration (referenced, not copied)", "authoritative", C449, "-"),
}
STAGE4_IDS = ["REPRO_MANIFEST", "S2A_DECISION", "S3D_DECISION", "S3D_PAIRED", "S3D_EXTREME", "S3N_DECISION",
              "S3N_CONTRASTS", "H4_SCALE", "H4_COMPONENTS", "H4_BOUNDARY", "S2B_INTEGRATION", "S2B_CONTRASTS",
              "S2B_OPPOSITE", "S2B_AMPLITUDE", "S2B_BETWEEN", "S2B_REPORT", "S5B_FS", "S5B_COMP", "S5B_COMPRESSION",
              "S5B_GEOMETRY", "S5B_FIDELITY", "S5B_DECOMP", "COR_REGFID", "COR_MANIFEST"]

READ_LOG = []
_SHA = {}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def path_of(sid):
    p = Path(SRC[sid][3])
    return p if p.is_absolute() else A / p


def sha256(p):
    p = Path(p)
    if str(p) not in _SHA:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _SHA[str(p)] = h.hexdigest()
    return _SHA[str(p)]


def rd(sid, **kw):
    p = path_of(sid)
    READ_LOG.append(str(p))
    sha256(p)
    return pd.read_csv(p, sep="\t", **kw)


def rj(sid):
    p = path_of(sid)
    READ_LOG.append(str(p))
    sha256(p)
    return json.loads(p.read_text())


def rt(sid):
    p = path_of(sid)
    READ_LOG.append(str(p))
    sha256(p)
    return p.read_text()


def roster_sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def completion_status(p):
    c = p.parent / "completion.json"
    if not c.exists():
        return "no completion.json in directory"
    try:
        d = json.loads(c.read_text())
        return str(d.get("status", d.get("state", "present")))
    except Exception:
        return "unreadable"


def ci_parse(s):
    if not isinstance(s, str):
        return (np.nan, np.nan)
    m = re.findall(r"-?\d+\.\d+|-?\d+", s)
    return (float(m[0]), float(m[1])) if len(m) >= 2 else (np.nan, np.nan)


def fmt(x, d=3):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "n/a"
        return f"{float(x):.{d}f}"
    except Exception:
        return str(x)


def md_table(df, digits=4):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("n/a" if np.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append(str(v).replace("|", "/"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_tsv(df, dest, name):
    p = dest / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    if name.endswith(".gz"):
        with gzip.open(tmp, "wt") as f:
            df.to_csv(f, sep="\t", index=False)
    else:
        df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, p)
    return p


def write_text(dest, name, text):
    p = dest / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)
    return p


# ---------------------------------------------------------------------------------------------------------------
# paired ordering helpers (recalculation)
# ---------------------------------------------------------------------------------------------------------------
def paired_scores(df):
    """participant-level paired score: 1 if movie logit > rest logit, 0.5 on ties, 0 otherwise."""
    w = df.pivot_table(index=["participant_id", "site"], columns="condition", values="logit", aggfunc="first")
    s = np.where(w["movie"] > w["rest"], 1.0, np.where(w["movie"] == w["rest"], 0.5, 0.0))
    return pd.Series(s, index=w.index)


def strat_boot_lower(diff, sites, n_boot, alpha, seed):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, float)
    sites = np.asarray(sites)
    n = len(diff)
    groups = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    stats = np.empty(n_boot)
    chunk = 2000
    for a in range(0, n_boot, chunk):
        b = min(n_boot, a + chunk)
        tot = np.zeros(b - a)
        for g in groups:
            idx = rng.integers(0, len(g), size=(b - a, len(g)))
            tot += diff[g][idx].sum(axis=1)
        stats[a:b] = tot / n
    return float(np.quantile(stats, alpha, method="linear"))


# ---------------------------------------------------------------------------------------------------------------
def main():
    for d in (DEST7, DEST4):
        d.mkdir(parents=True, exist_ok=True)
    (DEST7 / "figures").mkdir(exist_ok=True)
    log(f"Stage 7A integrated evaluation; job {JOB}; smoke={SMOKE}; dest7={DEST7}; dest4={DEST4}")
    verif = []

    def check(name, ok, detail="", status=None):
        st = status or ("PASS" if ok else "FAIL")
        verif.append(dict(check=name, status=st, detail=str(detail)))
        log(f"  [{st}] {name}: {detail}")

    impl_sha = sha256(Path(__file__).resolve())

    # ---------------- 1. authoritative source registry ----------------
    reg_rows = []
    for sid, (stage, exp, job, rel, role, sup, coh, lim) in SRC.items():
        p = path_of(sid)
        ex = p.exists()
        reg_rows.append(dict(source_id=sid, stage=stage, experiment=exp, job=job,
                             path=str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p),
                             sha256=sha256(p) if ex else "MISSING", completion=completion_status(p) if ex else "MISSING",
                             role=role, supersession=sup, cohort=coh, limitations=lim))
        check(f"source exists: {sid}", ex, str(p.name))
    registry = pd.DataFrame(reg_rows)
    for sid, need in [("S2B_COMPLETION", "COMPLETE"), ("S5B_COMPLETION", "COMPLETE"), ("COR_COMPLETION", "COMPLETE")]:
        st = registry.loc[registry.source_id == sid, "completion"].iloc[0]
        check(f"completion status {sid}", st.upper().startswith(need), st)
    repro = rj("REPRO_MANIFEST")
    rtxt = json.dumps(repro)
    check("reproduction manifest resolves jobs 9335499/9335500/9335501/9339796",
          all(j in rtxt for j in ["9335499", "9335500", "9335501", "9339796"]), "resolved via manifest, not by largest ID")
    cor_man = rj("COR_MANIFEST")
    fs = cor_man.get("files_sha256", {})
    mism = []
    for name, h in fs.items():
        if Path(name).name == "log.txt":
            continue  # log was hashed while still open; excluded by design
        q = A / COR / Path(name).name
        if q.exists() and sha256(q) != h:
            mism.append(name)
    check("corrected files match authoritative_results_manifest SHA-256", len(fs) > 0 and not mism,
          f"{len(fs)} files listed (log.txt excluded: hashed while open); mismatches={mism}")
    check("Stage 2B authoritative resume log 9874000 present", path_of("S2B_RESUME_LOG").exists(), "log_resume_9874000.txt")
    rt("S2B_RESUME_LOG")

    # ---------------- 2. cohort accounting ----------------
    log("cohort accounting")
    coh = rj("COHORTS")
    r60 = rd("ROSTER60", usecols=["participant_id", "site"])
    r449 = rd("ROSTER449", usecols=["participant_id", "site"])
    r389 = rd("ROSTER389", usecols=["participant_id", "site"])
    rd("FOLDS449", nrows=5)
    split = rj("SPLIT_JSON")
    _pid = lambda e: e["id"] if isinstance(e, dict) else e
    reserve = {_pid(e) for e in split["reserve"]}  # ids only; site/acquisition fields not used
    dev488 = {_pid(e) for e in split["development"]}
    plan = rj("ISC_PLAN")
    isc = {k for k, v in plan["subjects"].items() if v.get("eligible") and v.get("group") == "benchmark_reserve"}
    s60, s449, s389 = set(r60.participant_id), set(r449.participant_id), set(r389.participant_id)
    # 425: 449 participants with Positive AND Negative emotion RMS maps (existence test only; nothing opened)
    emo = {p for p in s449 if (EMO / p / "positive_rms.nii.gz").exists() and (EMO / p / "negative_rms.nii.gz").exists()}

    def sites(df, ids=None):
        d = df if ids is None else df[df.participant_id.isin(ids)]
        return int((d.site == "HBNsiteRU").sum()), int((d.site == "HBNsiteCBIC").sum())

    site_all = pd.concat([r449, r60]).drop_duplicates("participant_id").set_index("participant_id").site
    coh_rows = [
        dict(cohort="historical methodological 60", n=len(s60), RU=sites(r60)[0], CBIC=sites(r60)[1],
             definition="config/methodological_roster_60.tsv", role="Stages 1-4 historical exploratory work",
             overlap="subset of development 449", status="reproduced historical; not independent validation",
             roster_sha256=roster_sha(s60), images_or_outcomes_read_here="no"),
        dict(cohort="development 449", n=len(s449), RU=sites(r449)[0], CBIC=sites(r449)[1],
             definition="config/development_cohort_449.tsv", role="Stage 5A/5B nested CV, Stage 6 clinical (449)",
             overlap="contains the 60 and the 389", status="development; used for all selection",
             roster_sha256=roster_sha(s449), images_or_outcomes_read_here="no"),
        dict(cohort="confirmation 389", n=len(s389), RU=sites(r389)[0], CBIC=sites(r389)[1],
             definition="449 minus 60", role="Stage 2B reliability; matched discrimination from OUT-OF-FOLD development predictions",
             overlap=f"overlap with 60 = {len(s389 & s60)}", status="nonoverlapping with 60 but part of development; not untouched",
             roster_sha256=roster_sha(s389), images_or_outcomes_read_here="no"),
        dict(cohort="emotion-aware clinical 425", n=len(emo), RU=int((site_all.reindex(sorted(emo)) == "HBNsiteRU").sum()),
             CBIC=int((site_all.reindex(sorted(emo)) == "HBNsiteCBIC").sum()),
             definition="449 with positive_rms and negative_rms maps (file existence only)",
             role="Stage 6 emotion-aware clinical models", overlap="subset of 449", status="development",
             roster_sha256=roster_sha(emo), images_or_outcomes_read_here="no (existence test only)"),
        dict(cohort="benchmark reserve 121", n=len(reserve), RU=np.nan, CBIC=np.nan,
             definition="metadata/stage4_predictive_benchmark_v01.json['reserve'] (ids only)",
             role="PROPOSED primary benchmark cohort", overlap=f"overlap with 449 = {len(reserve & s449)}; with 488 = {len(reserve & dev488)}",
             status="PROTECTED: not read (site counts deliberately not derived)", roster_sha256=roster_sha(reserve),
             images_or_outcomes_read_here="no"),
        dict(cohort="ISC-admitted reserve 108", n=len(isc), RU=np.nan, CBIC=np.nan,
             definition="ISC plan.json subjects eligible & group=benchmark_reserve (ids only)",
             role="PROPOSED sensitivity cohort", overlap=f"subset of 121: {isc <= reserve}; overlap with 449 = {len(isc & s449)}",
             status="PROTECTED: not read", roster_sha256=roster_sha(isc), images_or_outcomes_read_here="no"),
    ]
    cohort_df = pd.DataFrame(coh_rows)
    check("60 cohort: n=60, RU 30 / CBIC 30", (len(s60), *sites(r60)) == (60, 30, 30), sites(r60))
    check("449 cohort: n=449, RU 266 / CBIC 183", (len(s449), *sites(r449)) == (449, 266, 183), sites(r449))
    check("389 cohort: n=389, RU 236 / CBIC 153", (len(s389), *sites(r389)) == (389, 236, 153), sites(r389))
    check("389 = 449 minus 60; 60 within 449; 389 and 60 disjoint", s389 == s449 - s60 and s60 <= s449 and not (s389 & s60), "")
    check("roster SHA-256 match cohorts.json (60/449/389)",
          roster_sha(s60) == coh["methodological_60"]["roster_sha256"] and roster_sha(s449) == coh["development_449"]["roster_sha256"]
          and roster_sha(s389) == coh["confirmation_389"]["roster_sha256"], "sha256 of newline-joined sorted ids")
    check("emotion-aware clinical cohort = 425", len(emo) == 425, len(emo))
    check("reserve 121 disjoint from 449 and from 488 development (ids only)",
          len(reserve) == 121 and not (reserve & s449) and not (reserve & dev488), "")
    check("ISC reserve 108 nested in 121; ids sha matches cohorts.json",
          len(isc) == 108 and isc <= reserve and roster_sha(isc) == coh["isc_admitted_reserve"]["ids_sha256"], "")

    # ---------------- 3. load authoritative tables ----------------
    log("loading source tables")
    ir = rd("S2B_INTEGRATION").set_index("representation")
    mperf = rd("S2B_MATCHED")
    hist = rd("S2B_HIST")
    g0ni = rd("S2B_G0NI")
    rc = rd("S2B_CONTRASTS")
    opp = rd("S2B_OPPOSITE")
    amp = rd("S2B_AMPLITUDE")
    bv = rd("S2B_BETWEEN")
    ident = rd("S2B_IDENT")
    tech = rd("S2B_TECH")
    rep2b = rt("S2B_REPORT")
    ni = rd("S5B_NI")
    fsc = rd("S5B_FS")
    comp = rd("S5B_COMP")
    compr = rd("S5B_COMPRESSION")
    geom = rd("S5B_GEOMETRY")
    fid = rd("S5B_FIDELITY")
    fid = fid[[c for c in fid.columns if not c.startswith("regional_")]]  # superseded columns dropped on read
    xrob = rd("S5B_XROBUST")
    xmet = rd("S5B_XMETRICS")
    xmet = xmet[~xmet.config.astype(str).str.startswith("A5A_")]  # superseded stored-reference rows dropped
    fixed = rd("S5B_FIXED")
    sel = rd("S5B_SELECTED")
    perf = rd("S5B_PERF")
    perf = perf[~perf.config.astype(str).str.startswith("A5A_")]
    decomp = rd("S5B_DECOMP")
    cand = rj("S5B_CANDIDATE")
    msens = rd("S5B_MARGIN")
    rj("S5B_CONFIG")
    rj("S5B_COMPLETION")
    cperf = rd("COR_PERF")
    ccon = rd("COR_CONTRASTS")
    ccon["status"] = np.where(ccon.adj_ci_low > 0, "supported positive", np.where(ccon.adj_ci_high < 0, "supported negative", "inconclusive"))
    ccon = ccon.sort_values(["contrast", "primary"], ascending=[True, False]).reset_index(drop=True)
    cx = rd("COR_XSITE")
    creg = rd("COR_REGFID")
    cperm = rd("COR_PERM")
    cshuf = rd("COR_SHUFFLE")
    chyp = rd("COR_HYPER")
    chist = rd("COR_HIST")
    rj("COR_COMPLETION")
    rj("S5A_COMPLETION")
    rt("S5A_ADDENDUM")
    h4s = rd("H4_SCALE")
    h4c = rd("H4_COMPONENTS")
    h4b = rd("H4_BOUNDARY")
    s3d = rj("S3D_DECISION")
    s3dp = rd("S3D_PAIRED")
    s3de = rd("S3D_EXTREME")
    s3n = rj("S3N_DECISION")
    s3nc = rd("S3N_CONTRASTS")
    s2a = rj("S2A_DECISION")
    rj("S1_COMPLETION")
    clin = rd("S6_RESULTS")
    cman = rj("S6_MANIFEST")

    # ---------------- 4. recalculation from saved predictions ----------------
    log("recalculating paired ordering accuracy from saved predictions")
    oof = pd.read_csv(path_of("S5B_OOF"), sep="\t")
    READ_LOG.append(str(path_of("S5B_OOF")))
    oof = oof[(oof.classifier == "imaging_only") & (oof.variant == "selected")]
    scores = {r: paired_scores(oof[oof.representation == r]) for r in REPS13}
    recalc = []
    for r in REPS13:
        s = scores[r]
        ids = s.index.get_level_values(0)
        a449 = float(s.mean())
        a389 = float(s[ids.isin(s389)].mean())
        t449 = mperf[(mperf.cohort == "full_449") & (mperf.representation == r)].paired_ordering_accuracy.iloc[0]
        t389 = mperf[(mperf.cohort == "target_389") & (mperf.representation == r)].paired_ordering_accuracy.iloc[0]
        recalc.append(dict(quantity="paired ordering accuracy", representation=r, cohort="449", n=len(s),
                           recalculated=a449, source=t449, abs_diff=abs(a449 - t449)))
        recalc.append(dict(quantity="paired ordering accuracy", representation=r, cohort="389", n=int(ids.isin(s389).sum()),
                           recalculated=a389, source=t389, abs_diff=abs(a389 - t389)))
    coof = pd.read_csv(path_of("COR_OOF"), sep="\t")
    READ_LOG.append(str(path_of("COR_OOF")))
    cscores = {}
    for c, g in coof.groupby("config"):
        cscores[c] = paired_scores(g)
        t = cperf[cperf.config == c].paired_ordering_accuracy.iloc[0]
        recalc.append(dict(quantity="corrected Stage 5A paired ordering accuracy", representation=c, cohort="449",
                           n=len(cscores[c]), recalculated=float(cscores[c].mean()), source=t,
                           abs_diff=abs(float(cscores[c].mean()) - t)))
    xp = pd.read_csv(path_of("S5B_XPRED"), sep="\t")
    READ_LOG.append(str(path_of("S5B_XPRED")))
    xp = xp[(xp.classifier == "imaging_only") & (xp.variant == "selected")]
    for (r, sc), g in xp.groupby(["representation", "scheme"]):
        t = xrob[(xrob.representation == r) & (xrob.scheme == sc)]
        if len(t):
            v = float(paired_scores(g).mean())
            recalc.append(dict(quantity=f"cross-site paired ordering {sc}", representation=r, cohort="449 (held-out site)",
                               n=g.participant_id.nunique(), recalculated=v, source=t.paired_accuracy.iloc[0],
                               abs_diff=abs(v - t.paired_accuracy.iloc[0])))
    cxp = pd.read_csv(path_of("COR_XPRED"), sep="\t")
    READ_LOG.append(str(path_of("COR_XPRED")))
    cxp["site"] = cxp["participant_id"].map(site_all)
    for (c, sc), g in cxp.groupby(["config", "scheme"]):
        t = cx[(cx.config == c) & (cx.scheme == sc)]
        v = float(paired_scores(g).mean())
        recalc.append(dict(quantity=f"corrected cross-site paired ordering {sc}", representation=c, cohort="449 (held-out site)",
                           n=g.participant_id.nunique(), recalculated=v, source=t.paired_ordering_accuracy.iloc[0],
                           abs_diff=abs(v - t.paired_ordering_accuracy.iloc[0])))
    recalc = pd.DataFrame(recalc)
    for q, g in recalc.groupby("quantity"):
        check(f"independent recalculation: {q}", (g.abs_diff < 1e-7).all(), f"{len(g)} values; max |diff| = {g.abs_diff.max():.2e} (tolerance 1e-7: source tables stored to ~8 decimals; one participant = 1/449)")
    for r in REPS8:
        v = ir.loc[r, "matched_cohort_paired_accuracy"]
        t = mperf[(mperf.cohort == "target_389") & (mperf.representation == r)].paired_ordering_accuracy.iloc[0]
        if abs(v - t) > 1e-7:
            check(f"integration summary matched-389 = matched table ({r})", False, f"{v} vs {t}")
    check("integration summary matched-389 accuracies equal matched-cohort table", True, "8 representations")

    # independent noninferiority re-check (verification only; different RNG stream)
    log(f"independent noninferiority re-check ({N_BOOT_CHECK} replicates)")
    ref = scores["G0m"]
    nich = []
    for row in ni.itertuples():
        d = (scores[row.processed] - ref).loc[ref.index]
        lb = strat_boot_lower(d.values, d.index.get_level_values(1), N_BOOT_CHECK, 0.05 / row.family_size, SEED_CHECK)
        nich.append(dict(family="Stage 5B primary NI vs G0m", contrast=row.contrast_id, processed=row.processed,
                         difference_recalc=float(d.mean()), difference_source=row.difference,
                         adj_lower_recalc=lb, adj_lower_source=row.adjusted_one_sided_lower,
                         class_recalc="PASS" if lb > -MARGIN else "not established", class_source=row.noninferiority))
    for row in fsc.itertuples():
        d = (scores[row.downsampled] - scores[row.matched_gaussian]).loc[ref.index]
        lb = strat_boot_lower(d.values, d.index.get_level_values(1), N_BOOT_CHECK, 0.05 / row.family_size, SEED_CHECK + 1)
        nich.append(dict(family="Stage 5B filtering vs sampling", contrast=f"{row.downsampled}-{row.matched_gaussian}",
                         processed=row.downsampled, difference_recalc=float(d.mean()), difference_source=row.difference,
                         adj_lower_recalc=lb, adj_lower_source=row.adjusted_one_sided_lower,
                         class_recalc="PASS" if lb > -MARGIN else "not established",
                         class_source=row.noninferiority_vs_prefilter))
    nich = pd.DataFrame(nich)
    nich["class_source_norm"] = nich.class_source.astype(str).str.upper().str.contains("PASS").map({True: "PASS", False: "not established"})
    agree = (nich.class_recalc == nich.class_source_norm)
    tol = 0.006 if not SMOKE else 0.015
    check("independent bootstrap re-check: noninferiority classifications agree", agree.all(),
          f"{int(agree.sum())}/{len(nich)} agree; max |Δ lower bound| = {(nich.adj_lower_recalc - nich.adj_lower_source).abs().max():.4f}")
    check("independent bootstrap re-check: adjusted lower bounds within tolerance",
          ((nich.adj_lower_recalc - nich.adj_lower_source).abs() < tol).all(), f"tolerance {tol} (Monte Carlo)")
    check("point differences recalculated exactly", ((nich.difference_recalc - nich.difference_source).abs() < 1e-7).all(), "tolerance 1e-7")

    # ---------------- 5. representation registry ----------------
    log("representation registry")
    g = geom.set_index("representation")
    cmp_ = compr.set_index("representation")

    def avail(rep, what):
        if what == "reliability":
            return "evaluated (Stage 2B, 389)" if rep in REPS8 or rep == "B" else "not evaluated"
        if what == "condition":
            if rep in REPS13 or rep == "B":
                return "evaluated (Stage 5B, 449; matched 389)"
            if rep.startswith("A"):
                return "evaluated (Stage 5A corrected, 449)"
        if what == "fidelity":
            return "evaluated (Stage 5B/9894342)" if rep in REPS13 and rep != "G0" else ("reference" if rep == "G0" else "not evaluated")
        if what == "cross_site":
            return "evaluated" if rep in REPS13 or rep in ("B", "A1", "A3b", "A4", "A7", "A8", "A9", "A10a", "A10b", "A6") else "not evaluated"
        if what == "identification":
            return "evaluated (Stage 2B)" if rep in REPS8 or rep == "B" else "not evaluated"
        return "not evaluated"

    reg_def = {
        "G0": ("original", "production PSC-SD map on the full shared mask (minus invalid subset voxels)", "shared mask"),
        "G0m": ("original (matched support)", "G0 restricted to common support C (shared mask AND kernel mass >= 0.5 at all scales)", "C"),
        "G2": ("Gaussian", "mask-aware Gaussian FWHM 2 mm on C", "C"), "G4": ("Gaussian", "mask-aware Gaussian FWHM 4 mm on C", "C"),
        "G6": ("Gaussian", "mask-aware Gaussian FWHM 6 mm on C", "C"), "G8": ("Gaussian", "mask-aware Gaussian FWHM 8 mm on C", "C"),
        "G9": ("Gaussian", "mask-aware Gaussian FWHM 9 mm on C", "C"), "G12": ("Gaussian", "mask-aware Gaussian FWHM 12 mm on C", "C"),
        "D4": ("downsampled", "G6 sampled at C[::2,::2,::2], 4 mm grid", "C[::2]"),
        "D6": ("downsampled", "G9 sampled at C[::3,::3,::3], 6 mm grid", "C[::3]"),
        "D8": ("downsampled", "G12 sampled at C[::4,::4,::4], 8 mm grid", "C[::4]"),
        "F": ("component", "fine component F = G0m - G4", "C"), "M": ("component", "middle component M = G4 - G8", "C"),
        "B": ("component", "broad component B = G8 (alias; F + M + B = G0m)", "C"),
        "A4": ("anatomical (corrected)", "63 Harvard-Oxford regional summaries, C-order atlas (corrected 9894342)", "atlas regions"),
        "A6": ("anatomical shuffle control", "within-stratum voxel shuffling control (3 seeds), corrected strata", "atlas strata"),
        "A1": ("global summary", "Stage 5A A1 global/nonspatial summary features", "-"),
        "A3b": ("global summary", "Stage 5A A3b summary features", "-"),
        "A7": ("technical", "Stage 5A A7 technical/nuisance features", "-"),
        "A8": ("anatomical + technical", "Stage 5A A8 (corrected regional + technical)", "atlas regions"),
        "A9": ("summary + technical", "Stage 5A A9", "-"),
        "A10a": ("alternative image family", "Stage 5A A10a (alternative derived maps)", "-"),
        "A10b": ("alternative image family", "Stage 5A A10b (alternative derived maps)", "-"),
    }
    rr = []
    for rep, (fam, dfn, sup) in reg_def.items():
        gk = rep if rep in g.index else None
        rr.append(dict(representation=rep, family=fam, definition=dfn, support=sup,
                       grid_shape=g.loc[gk, "grid_shape"] if gk else "-",
                       voxel_spacing_mm=g.loc[gk, "voxel_spacing_mm"] if gk else np.nan,
                       gaussian_fwhm_mm=g.loc[gk, "gaussian_fwhm_mm"] if gk else np.nan,
                       full_grid_voxels=g.loc[gk, "full_grid_voxels"] if gk else np.nan,
                       reliability=avail(rep, "reliability"), condition_information=avail(rep, "condition"),
                       fidelity=avail(rep, "fidelity"), cross_site=avail(rep, "cross_site"),
                       identification=avail(rep, "identification"),
                       clinical="not evaluated as a controlled scale comparison",
                       notes=("regional reliability endpoint (Stage 2B) is NOT A4 feature reliability" if rep == "A4" else
                              "values identical to G8" if rep == "B" else "")))
    repreg = pd.DataFrame(rr)

    # ---------------- 6. integrated comparison ----------------
    log("integrated representation summary")
    perf_i = perf.set_index("config")
    ident_w = ident[(ident["map"] == "signed") & (ident.scope == "within_site_weighted") & ident.similarity.str.startswith("pearson")]
    bvs = bv[(bv["map"] == "signed") & (bv.scope == "within_site")]
    opps = opp[opp["map"] == "signed"].pivot(index="representation", columns="measure", values="median")

    def bv_row(rep):
        for cs in ("native_matched", "lattice_matched"):
            q = bvs[(bvs.coordinate_set == cs) & (bvs.representation == rep)]
            if len(q):
                return q.iloc[0], cs
        return None, None

    def ident_row(rep):
        for cs in ("native_matched", "lattice_matched"):
            q = ident_w[(ident_w.coordinate_set == cs) & (ident_w.representation == rep)]
            if len(q):
                return q.iloc[0], cs
        return None, None

    def fid_val(rep, target):
        comp_ = "direct_sampled_coordinates" if rep.startswith("D") else "native_common_support"
        q = fid[(fid.representation == rep) & (fid.target == target) & (fid.comparison == comp_)]
        return (float(q.pearson_median.iloc[0]), comp_) if len(q) else (np.nan, "not evaluated")

    def creg_val(rep, target):
        q = creg[(creg.representation == rep) & (creg.target == target)]
        return (float(q.regional_mean_pearson_corrected_median.iloc[0]), q.comparison.iloc[0]) if len(q) else (np.nan, "not evaluated")

    summ, longf = [], []

    def L(rep, endpoint, value, cohort, n, source, support, definition, lo=np.nan, hi=np.nan, avail_="evaluated"):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            avail_ = "not evaluated" if avail_ == "evaluated" else avail_
        longf.append(dict(representation=rep, endpoint=endpoint, value=value, ci95_low=lo, ci95_high=hi, cohort=cohort,
                          n=n, source_id=source, support=support, definition=definition, availability=avail_))
        return value

    for rep in REPS8:
        x = ir.loc[rep]
        pc = perf_i.loc[f"{rep}__img"] if f"{rep}__img" in perf_i.index else None
        mr = mperf[(mperf.cohort == "target_389") & (mperf.representation == rep)].iloc[0]
        lo, hi = ci_parse(x.matched_cohort_ci)
        b, bcs = bv_row(rep)
        idr, ics = ident_row(rep)
        cm = cmp_.loc[rep] if rep in cmp_.index else None
        sup = "C" if rep not in ("G0", "D8") else ("shared mask" if rep == "G0" else "C[::4] lattice")
        row = dict(representation=rep, role=x.reference_role, support=sup)
        row["paired_accuracy_matched389"] = L(rep, "paired ordering accuracy", float(x.matched_cohort_paired_accuracy), "389", 389, "S2B_MATCHED", sup, "movie logit > rest logit, ties 0.5; out-of-fold development predictions", lo, hi)
        row["ranking_loss_matched389"] = L(rep, "pooled paired ranking loss", float(mr.ranking_loss), "389", 389, "S2B_MATCHED", sup, "pooled paired ranking loss")
        row["paired_accuracy_449"] = L(rep, "paired ordering accuracy", float(x.stage5b_paired_accuracy_449), "449", 449, "S5B_PERF", sup, "out-of-fold, nested CV")
        row["ranking_loss_449"] = L(rep, "pooled paired ranking loss", float(pc.ranking_loss) if pc is not None else np.nan, "449", 449, "S5B_PERF", sup, "pooled")
        row["auroc_449"] = L(rep, "AUROC (map-level)", float(pc.auroc) if pc is not None else np.nan, "449", 449, "S5B_PERF", sup, "map-level, pooled out-of-fold")
        row["balanced_accuracy_449"] = L(rep, "balanced accuracy (threshold 0.5)", float(pc.balanced_accuracy) if pc is not None else np.nan, "449", 449, "S5B_PERF", sup, "fixed threshold")
        for k, lab in [("cross_site_paired_RU_to_CBIC", "cross-site paired ordering RU→CBIC"), ("cross_site_paired_CBIC_to_RU", "cross-site paired ordering CBIC→RU"),
                       ("cross_site_balanced_RU_to_CBIC", "cross-site balanced accuracy RU→CBIC"), ("cross_site_balanced_CBIC_to_RU", "cross-site balanced accuracy CBIC→RU")]:
            row[k] = L(rep, lab, float(x[k]), "449 (held-out site)", 183 if "to_CBIC" in k else 266, "S5B_XROBUST", sup, "train one site, test the other")
        for m in ("rest", "movie", "signed"):
            clo, chi = ci_parse(x[f"within_{m}_ci"])
            row[f"within_{m}_agreement"] = L(rep, f"within-participant split-half agreement ({m})", float(x[f"within_{m}_spearman"]), "389", 389, "S2B_INTEGRATION", sup, "median participant Spearman between distributed 12-frame-block split halves (within session)", clo, chi)
        row["within_absolute_agreement"] = L(rep, "within-participant split-half agreement (absolute change)", float(x.within_absolute_spearman), "389", 389, "S2B_INTEGRATION", sup, "secondary")
        for m in ("rest", "movie", "signed"):
            row[f"across_voxel_{m}_agreement"] = L(rep, f"across-person voxel agreement ({m})", float(x[f"across_voxel_{m}_spearman"]), "389", 389, "S2B_INTEGRATION", sup, "median over sampled voxels of across-participant split-half Spearman")
        row["regional_signed_agreement"] = L(rep, "regional signed agreement", float(x.regional_signed_spearman), "389", 389, "S2B_INTEGRATION", "63 regions (C-order atlas)", "median over regions; NOT A4 feature reliability")
        row["signed_rms_retention"] = L(rep, "signed amplitude (centered RMS) retention vs G0m", float(x.centered_rms_retention_signed_vs_G0m), "389", 389, "S2B_AMPLITUDE", sup, "relative amplitude; not an additive fraction")
        row["between_person_variance_retention"] = L(rep, "between-person variance retention (signed, within site)", float(b.between_var_ratio_median) if b is not None else np.nan, "389", 389, "S2B_BETWEEN", bcs or "-", "median per-coordinate ratio vs G0m")
        row["error_variance_ratio_median"] = L(rep, "disagreement (error) variance ratio vs G0m, median", float(b.error_var_ratio_median) if b is not None else np.nan, "389", 389, "S2B_BETWEEN", bcs or "-", "var(A-B)/2 ratio")
        row["error_variance_ratio_total"] = L(rep, "disagreement (error) variance ratio vs G0m, total", float(b.error_var_ratio_total) if b is not None else np.nan, "389", 389, "S2B_BETWEEN", bcs or "-", "ratio of summed variances")
        row["normalized_disagreement"] = L(rep, "normalized disagreement (signed, within site)", float(x.normalized_disagreement_signed_within_site), "389", 389, "S2B_BETWEEN", sup, "var(A-B)/2 ÷ var((A+B)/2), total")
        row["opposite_subset_fidelity"] = L(rep, "opposite-subset fidelity (signed Pearson, processed vs original opposite half)", (float(opps.loc[rep, "processed_vs_original_opposite_pearson"]) if rep in opps.index else
                                             float(opps["original_vs_original_pearson"].iloc[0]) if rep == "G0m" else np.nan), "389", 389, "S2B_OPPOSITE", sup,
                                             "fidelity is not biological ground truth" + ("; G0m value = original_vs_original (definitional reference)" if rep == "G0m" else ""))
        row["identification_accuracy"] = L(rep, "identification accuracy (signed, within site)", float(idr.accuracy_mean_directions) if idr is not None else np.nan, "389", 389, "S2B_IDENT", ics or "-", "mean of both directions; ceiling")
        row["identification_gap"] = L(rep, "within-minus-between similarity gap (signed)", float(idr.within_minus_between) if idr is not None else np.nan, "389", 389, "S2B_IDENT", ics or "-", "Pearson similarity")
        row["grid_voxels"] = L(rep, "full-grid voxels", float(cm.full_grid_voxels) if cm is not None else 902629.0, "-", np.nan, "S5B_COMPRESSION" if cm is not None else "S5B_GEOMETRY", sup, "grid size (not file size)")
        row["valid_samples_median"] = L(rep, "valid spatial samples (median)", float(x.spatial_samples_median), "389", 389, "S2B_INTEGRATION", sup, "median valid samples")
        row["compression_vs_shared_mask"] = L(rep, "valid-sample compression vs shared mask", float(x.compression_ratio_vs_shared_mask_measured), "389", 389, "S2B_INTEGRATION", sup, "ratio of valid samples")
        for t in ("rest", "movie", "movie_minus_rest"):
            v, c_ = fid_val(rep, t)
            L(rep, f"image fidelity Pearson vs G0m ({t})", v, "449", 449, "S5B_FIDELITY", c_, "nonregional; not ground truth")
            v, c_ = creg_val(rep, t)
            L(rep, f"corrected regional-mean fidelity Pearson vs G0m ({t})", v, "449", 449, "COR_REGFID", c_, "corrected C-order atlas")
        summ.append(row)
    isumm = pd.DataFrame(summ)
    lfmt = pd.DataFrame(longf)
    # additional representations evaluated for condition information only (Stage 5B) -> long format, flagged
    for rep in ["G2", "G6", "G9", "D4", "D6"]:
        pc = perf_i.loc[f"{rep}__img"]
        L(rep, "paired ordering accuracy", float(pc.paired_ordering_accuracy), "449", 449, "S5B_PERF", "C", "out-of-fold")
        mr = mperf[(mperf.cohort == "target_389") & (mperf.representation == rep)].iloc[0]
        L(rep, "paired ordering accuracy", float(mr.paired_ordering_accuracy), "389", 389, "S2B_MATCHED", "C", "out-of-fold", mr.ci95_low, mr.ci95_high)
        L(rep, "within-participant split-half agreement (signed)", np.nan, "389", 389, "-", "-", "not part of Stage 2B frozen set", avail_="not evaluated")
    lfmt = pd.DataFrame(longf)

    # reliability-fidelity trade-offs
    tr = isumm[["representation", "within_signed_agreement", "across_voxel_signed_agreement", "signed_rms_retention",
                "between_person_variance_retention", "error_variance_ratio_median", "error_variance_ratio_total",
                "normalized_disagreement", "opposite_subset_fidelity", "paired_accuracy_matched389"]].copy()
    tr["error_variance_reduction_fold_median"] = 1 / tr.error_variance_ratio_median
    tr["error_variance_reduction_fold_total"] = 1 / tr.error_variance_ratio_total
    tr["between_variance_reduction_fold"] = 1 / tr.between_person_variance_retention
    btot = {r: (bv_row(r)[0].between_var_ratio_total if bv_row(r)[0] is not None else np.nan) for r in REPS8}
    tr["between_variance_ratio_total"] = tr.representation.map(btot)
    tr["between_variance_reduction_fold_total"] = 1 / tr.between_variance_ratio_total
    tr["image_fidelity_signed_pearson"] = [fid_val(r, "movie_minus_rest")[0] for r in tr.representation]
    tr["corrected_regional_fidelity_signed"] = [creg_val(r, "movie_minus_rest")[0] for r in tr.representation]
    tr["quantity_type"] = "derived descriptive (fold = 1/ratio); not inferential"

    # anchors
    anchors = [("G0m", "across_voxel_signed_agreement", 0.555), ("F", "across_voxel_signed_agreement", 0.436),
               ("M", "across_voxel_signed_agreement", 0.628), ("G12", "across_voxel_signed_agreement", 0.925),
               ("D8", "across_voxel_signed_agreement", 0.926), ("G0m", "within_signed_agreement", 0.622),
               ("G12", "within_signed_agreement", 0.906), ("D8", "within_signed_agreement", 0.906),
               ("G12", "between_person_variance_retention", 0.239), ("D8", "between_person_variance_retention", 0.239),
               ("G12", "signed_rms_retention", 0.211), ("D8", "signed_rms_retention", 0.220),
               ("G0m", "paired_accuracy_matched389", 0.884), ("G12", "paired_accuracy_matched389", 0.920),
               ("D8", "paired_accuracy_matched389", 0.925), ("G0m", "paired_accuracy_449", 0.886),
               ("G12", "paired_accuracy_449", 0.927), ("D8", "paired_accuracy_449", 0.927)]
    anc = []
    for rep, col, v in anchors:
        full = float(isumm.set_index("representation").loc[rep, col])
        anc.append(dict(anchor=f"{rep} {col}", stated=v, full_precision=full, abs_diff=abs(full - v),
                        status="match at stated precision" if abs(full - v) <= 0.0005 + 1e-12 else "DISCREPANCY (reported; source unchanged)"))
    cvals = cperf.set_index("config").paired_ordering_accuracy
    for c, v in [("A4", 0.940), ("A5", 0.902), ("A8", 0.935), ("A6s1", 0.724), ("A6s2", 0.722), ("A6s3", 0.728), ("A2", 0.5)]:
        anc.append(dict(anchor=f"corrected {c} paired accuracy", stated=v, full_precision=float(cvals[c]),
                        abs_diff=abs(float(cvals[c]) - v),
                        status="match at stated precision" if abs(float(cvals[c]) - v) <= 0.0005 + 1e-12 else "DISCREPANCY (reported; source unchanged)"))
    anc.append(dict(anchor="D8 full-grid reduction 60.94x", stated=60.94, full_precision=902629 / 14812,
                    abs_diff=abs(902629 / 14812 - 60.94), status="match at stated precision" if abs(902629 / 14812 - 60.94) < 0.005 else "DISCREPANCY"))
    e12 = float(tr.set_index("representation").loc["G12", "error_variance_reduction_fold_median"])
    b12 = float(tr.set_index("representation").loc["G12", "between_variance_reduction_fold"])
    anc.append(dict(anchor="G12 disagreement variance falls ~50-fold (median ratio)", stated=50, full_precision=e12,
                    abs_diff=abs(e12 - 50), status="approximately supported (median ratio); total-ratio fold is reported separately"))
    anc.append(dict(anchor="G12 between-person variance falls ~4-fold", stated=4, full_precision=b12, abs_diff=abs(b12 - 4),
                    status="approximately supported"))
    anc = pd.DataFrame(anc)
    nd = (anc.status.str.startswith("DISCREPANCY")).sum()
    check("anchors compared with full-precision values", True, f"{len(anc)} anchors; {nd} rounding discrepancies reported", status="PASS")
    check("A2 paired accuracy exactly 0.5", float(cvals["A2"]) == 0.5, float(cvals["A2"]))

    # ---------------- 7. condition information ----------------
    log("condition information summary")
    cond = []
    for r in cperf.itertuples():
        cond.append(dict(table="corrected Stage 5A configuration", item=r.config, label=r.label, paired_accuracy=r.paired_ordering_accuracy,
                         ci95_low=r.paired_ordering_accuracy_ci_low, ci95_high=r.paired_ordering_accuracy_ci_high,
                         auroc=r.auroc, balanced_accuracy=r.balanced_accuracy, ranking_loss=r.ranking_loss,
                         adj_ci_low=np.nan, adj_ci_high=np.nan, status=r.correction_status, family="-", source_id="COR_PERF"))
    for r in ccon.itertuples():
        cond.append(dict(table="corrected Stage 5A primary contrast", item=f"{r.contrast} {r.comparison}", label=r.endpoint,
                         paired_accuracy=r.difference, ci95_low=r.ci_low, ci95_high=r.ci_high, auroc=np.nan,
                         balanced_accuracy=np.nan, ranking_loss=np.nan, adj_ci_low=r.adj_ci_low, adj_ci_high=r.adj_ci_high,
                         status=f"{r.status}; folds positive {r.folds_positive}/{r.folds}", family="Stage 5A C1-C6 (Bonferroni 6, 5000 bootstrap)",
                         source_id="COR_CONTRASTS"))
    for r in cperm.itertuples():
        cond.append(dict(table="corrected A4 permutation null", item=r.statistic, label=r.version, paired_accuracy=r.observed,
                         ci95_low=r.null_mean, ci95_high=r.null_q95, auroc=np.nan, balanced_accuracy=np.nan, ranking_loss=np.nan,
                         adj_ci_low=r.null_max, adj_ci_high=np.nan, status=f"p = {r.p_value:.4f} ({r.n_permutations} permutations; columns: observed / null mean / null 95th pct / null max)",
                         family="single permutation test", source_id="COR_PERM"))
    for r in ni.itertuples():
        cond.append(dict(table="Stage 5B primary noninferiority vs G0m", item=r.contrast_id, label=f"{r.processed} - G0m",
                         paired_accuracy=r.difference, ci95_low=r.ci95_low, ci95_high=r.ci95_high, auroc=np.nan, balanced_accuracy=np.nan,
                         ranking_loss=np.nan, adj_ci_low=r.adjusted_one_sided_lower, adj_ci_high=np.nan,
                         status=f"{r.noninferiority} (margin {r.margin}, one-sided α={r.adjusted_alpha:.5f}, {r.n_boot} bootstrap)",
                         family="Stage 5B NI (9, one-sided Bonferroni)", source_id="S5B_NI"))
    for r in g0ni.itertuples():
        cond.append(dict(table="SECONDARY noninferiority vs G0 (Stage 2B)", item=r.contrast_id, label=f"{r.processed} - G0",
                         paired_accuracy=r.difference, ci95_low=r.ci95_low, ci95_high=r.ci95_high, auroc=np.nan, balanced_accuracy=np.nan,
                         ranking_loss=np.nan, adj_ci_low=r.adjusted_one_sided_lower, adj_ci_high=np.nan,
                         status=f"{r.noninferiority} (secondary only)", family="Stage 2B secondary (9)", source_id="S2B_G0NI"))
    for r in fsc.itertuples():
        cond.append(dict(table="Stage 5B filtering vs sampling", item=f"{r.downsampled} - {r.matched_gaussian}", label=f"spacing {r.target_spacing_mm} mm",
                         paired_accuracy=r.difference, ci95_low=r.ci95_low, ci95_high=r.ci95_high, auroc=np.nan, balanced_accuracy=np.nan,
                         ranking_loss=np.nan, adj_ci_low=r.adjusted_one_sided_lower, adj_ci_high=np.nan,
                         status=("PASS" if "PASS" in str(r.noninferiority_vs_prefilter).upper() else "not established"),
                         family=f"Stage 5B filtering-vs-sampling ({r.family_size})", source_id="S5B_FS"))
    for r in comp.itertuples():
        cond.append(dict(table="Stage 5B spatial component contrast", item=r.contrast_id, label=f"{r.component_a} - {r.component_b}",
                         paired_accuracy=r.paired_ordering_accuracy_difference, ci95_low=r.paired_ordering_accuracy_ci95_low,
                         ci95_high=r.paired_ordering_accuracy_ci95_high, auroc=r.auroc_difference, balanced_accuracy=np.nan,
                         ranking_loss=r.ranking_loss_difference, adj_ci_low=r.adj_low, adj_ci_high=r.adj_high, status=str(r.note),
                         family=f"Stage 5B components ({r.family_size})", source_id="S5B_COMP"))
    cond = pd.DataFrame(cond)
    a4c = float(cvals["A4"])
    check("no superseded A4 value (0.886) in condition table; corrected A4 used",
          abs(cond[(cond.table == "corrected Stage 5A configuration") & (cond.item == "A4")].paired_accuracy.iloc[0] - a4c) < 1e-12 and abs(a4c - 0.886) > 0.01, f"A4 = {a4c:.4f}")

    # ---------------- 8. compactness ----------------
    comp_rows = []
    for r in compr.itertuples():
        comp_rows.append(dict(representation=r.representation, grid_shape=r.grid_shape, full_grid_voxels=r.full_grid_voxels,
                              full_grid_reduction=r.full_grid_compression_measured, theoretical_stride_reduction=r.theoretical_compression,
                              valid_samples_median=r.median_valid, valid_reduction_vs_shared_mask=r.valid_compression_vs_shared_mask_median,
                              valid_reduction_vs_common_support=r.valid_compression_vs_common_support_median,
                              raw_float32_bytes_full_grid=r.raw_float32_bytes_full_grid,
                              classifier_dimensionality="PCA k selected in {8,16,32,64}; 64 in all folds (Stage 5B)",
                              paired_accuracy_449=float(perf_i.loc[f"{r.representation}__img", "paired_ordering_accuracy"]),
                              note="spatial-sample reduction; NOT NIfTI file size; distinct from classifier dimensionality"))
    for rep in ["G4", "G8", "G12", "F", "M"]:
        comp_rows.append(dict(representation=rep, grid_shape="91x109x91", full_grid_voxels=902629, full_grid_reduction=1.0,
                              theoretical_stride_reduction=1, valid_samples_median=float(ir.loc[rep, "spatial_samples_median"]),
                              valid_reduction_vs_shared_mask=float(ir.loc[rep, "compression_ratio_vs_shared_mask_measured"]),
                              valid_reduction_vs_common_support=1.0, raw_float32_bytes_full_grid=902629 * 4,
                              classifier_dimensionality="PCA k = 64 in all folds", paired_accuracy_449=float(perf_i.loc[f"{rep}__img", "paired_ordering_accuracy"]),
                              note="native grid; smoothing does not reduce sample count"))
    comp_rows.append(dict(representation="A4", grid_shape="63 regions", full_grid_voxels=np.nan, full_grid_reduction=np.nan,
                          theoretical_stride_reduction=np.nan, valid_samples_median=np.nan, valid_reduction_vs_shared_mask=np.nan,
                          valid_reduction_vs_common_support=np.nan, raw_float32_bytes_full_grid=np.nan,
                          classifier_dimensionality="up to 126 regional features (no PCA), C = 1 in all folds",
                          paired_accuracy_449=a4c, note="not a voxel grid; regional feature count is a separate quantity"))
    compact = pd.DataFrame(comp_rows)
    d8 = compr.set_index("representation").loc["D8"]
    check("D8 geometry 23x28x23 = 14,812; 902,629/14,812 = 60.94x",
          d8.grid_shape == "23x28x23" and int(d8.full_grid_voxels) == 23 * 28 * 23 == 14812 and abs(d8.full_grid_compression_measured - 902629 / 14812) < 1e-6
          and 91 * 109 * 91 == 902629, f"{d8.full_grid_compression_measured:.3f}")
    check("D8 affine origin and spacing (8 mm, origin (0,0,0))",
          g.loc["D8", "voxel_spacing_mm"] == 8 and str(g.loc["D8", "sampling_origin"]) == "(0,0,0)" and g.loc["D8", "geometry_status"] == "PASS", "")

    # ---------------- 9. cross-site ----------------
    xs = []
    for r in xrob.itertuples():
        xs.append(dict(representation=r.representation, scheme=r.scheme, n_test=r.n_test, paired_accuracy=r.paired_accuracy,
                       difference_vs_G0m=r.difference, ci95_low=r.ci95_low, ci95_high=r.ci95_high, ranking_loss=r.ranking_loss,
                       balanced_accuracy_fixed_threshold=r.balanced_accuracy, auroc=np.nan,
                       flags=";".join(f for f in ["flag_loss_gt_margin", "flag_below_chance", "flag_ranking_loss_deterioration",
                                                  "flag_severe_threshold_failure", "flag_site_disagreement"] if bool(getattr(r, f))) or "none",
                       source_id="S5B_XROBUST"))
    xm = xmet.set_index(["representation", "scheme"]) if "representation" in xmet.columns else None
    for row in xs:
        try:
            row["auroc"] = float(xmet[(xmet.config == f"{row['representation']}__img") & (xmet.scheme == row["scheme"])].auroc.iloc[0])
        except Exception:
            pass
    for r in cx.itertuples():
        xs.append(dict(representation=f"{r.config} (corrected 5A)", scheme=r.scheme, n_test=r.n_test_participants,
                       paired_accuracy=r.paired_ordering_accuracy, difference_vs_G0m=np.nan, ci95_low=r.paired_ordering_accuracy_ci_low,
                       ci95_high=r.paired_ordering_accuracy_ci_high, ranking_loss=r.ranking_loss,
                       balanced_accuracy_fixed_threshold=r.balanced_accuracy, auroc=r.auroc,
                       flags=";".join(f for f, v in [("one_class", r.one_class_flag), ("severe_threshold_failure", r.severe_threshold_failure)] if bool(v)) or "none",
                       source_id="COR_XSITE"))
    xsite = pd.DataFrame(xs)
    xsite["interpretation"] = "descriptive; no formal cross-site noninferiority test was pre-specified"

    # ---------------- 10. individual differences ----------------
    idr_rows = []
    for rep in REPS8:
        for scope in ("within_site_weighted", "HBNsiteRU", "HBNsiteCBIC", "pooled_across_sites"):
            for m in ("rest", "movie", "signed"):
                q = ident[(ident.representation == rep) & (ident.scope == scope) & (ident["map"] == m) & ident.similarity.str.startswith("pearson")]
                if not len(q):
                    continue
                q = q.sort_values("coordinate_set", key=lambda s: s.map({"native_matched": 0, "lattice_matched": 1, "native_full_mask": 2})).iloc[0]
                idr_rows.append(dict(representation=rep, scope=scope, map=m, coordinate_set=q.coordinate_set,
                                     identification_accuracy=q.accuracy_mean_directions, within_minus_between=q.within_minus_between,
                                     source_id="S2B_IDENT"))
        b, bcs = bv_row(rep)
        idr_rows.append(dict(representation=rep, scope="within_site", map="signed", coordinate_set=bcs,
                             identification_accuracy=np.nan, within_minus_between=np.nan,
                             between_person_variance_retention=b.between_var_ratio_median if b is not None else np.nan,
                             regional_between_variance_ratio=float(bv[(bv.coordinate_set == "regional (atlas regions)") & (bv.representation == rep) & (bv["map"] == "signed")].between_var_ratio_median.iloc[0]) if len(bv[(bv.coordinate_set == "regional (atlas regions)") & (bv.representation == rep) & (bv["map"] == "signed")]) else np.nan,
                             source_id="S2B_BETWEEN"))
    indiv = pd.DataFrame(idr_rows)
    indiv["caveat"] = "identification at ceiling; stable participant patterns may be non-neural; not evidence of clinically relevant traits"

    # ---------------- 11. clinical ----------------
    clin_t = clin[["model_id", "title", "target", "representation", "cohort", "n", "model", "r2", "mse", "mae", "status", "limitations"]].copy()
    clin_t["demographic_adjustment"] = clin_t.apply(lambda r: "yes" if re.search(r"DEM|sex|age|BMI|handedness", f"{r.model} {r.title}", re.I) else "no", axis=1)
    clin_t["family"] = clin_t.apply(lambda r: "CatBoost" if "catboost" in str(r.model_id).lower() else "Ridge (as recorded)", axis=1)
    clin_t["refit_here"] = "no"
    clin_t["outcomes_or_predictions_read_here"] = "no"
    clin_t["interpretation"] = "retained models; not a controlled spatial-scale comparison; condition information does not establish clinical utility"
    check("Stage 6: 9 retained clinical models reported", len(clin_t) == 9, len(clin_t))

    # ---------------- 12. Stage 4 consolidation tables ----------------
    log("Stage 4 consolidation tables")
    sc = []
    n1 = h4s[(h4s.config == "N1")]
    for r in n1.itertuples():
        for col, lab in [("spearman", "within-participant signed agreement"), ("across_participant_voxel_spearman", "across-person voxel agreement"),
                         ("amplitude_retention", "amplitude retention"), ("regional_variance_retention", "regional variance retention"),
                         ("fidelity_opposite_pearson", "opposite-subset fidelity Pearson"), ("identification_accuracy", "identification accuracy")]:
            sc.append(dict(cohort="historical 60", n=60, representation=f"N1 FWHM {int(r.fwhm)}", fwhm_mm=r.fwhm, endpoint=lab,
                           value=getattr(r, col), normalization="N1 shared full-recording denominator (distributed subsets)",
                           source_id="H4_SCALE"))
    fwhm = {"G0m": 0, "G4": 4, "G8": 8, "G12": 12, "D8": 12, "G0": 0}
    for rep in ["G0", "G0m", "G4", "G8", "G12", "D8"]:
        r = isumm.set_index("representation").loc[rep]
        for col, lab in [("within_signed_agreement", "within-participant signed agreement"), ("across_voxel_signed_agreement", "across-person voxel agreement"),
                         ("signed_rms_retention", "amplitude retention"), ("between_person_variance_retention", "between-person variance retention"),
                         ("opposite_subset_fidelity", "opposite-subset fidelity Pearson"), ("identification_accuracy", "identification accuracy"),
                         ("paired_accuracy_matched389", "paired ordering accuracy (matched 389)")]:
            sc.append(dict(cohort="confirmation 389", n=389, representation=rep, fwhm_mm=fwhm[rep], endpoint=lab, value=r[col],
                           normalization="production PSC-SD (Stage 2 maps), distributed 12-frame blocks", source_id="S2B_INTEGRATION"))
    for rep in ["G2", "G6", "G9", "D4", "D6"]:
        sc.append(dict(cohort="development 449", n=449, representation=rep, fwhm_mm=float(g.loc[rep, "gaussian_fwhm_mm"]),
                       endpoint="paired ordering accuracy (449)", value=float(perf_i.loc[f"{rep}__img", "paired_ordering_accuracy"]),
                       normalization="production PSC-SD", source_id="S5B_PERF"))
    sscale = pd.DataFrame(sc)
    sscale["note"] = "60 and 389 results are kept separate: different normalization and subset policies; juxtaposition is descriptive"

    cpr = []
    cpr.append(dict(component="identity", quantity="reconstruction F + M + B = G0m, max abs error (float64)",
                    value=float(decomp.decomposition_max_abs_float64.max()), cohort="449", source_id="S5B_DECOMP",
                    note="exact telescoping identity; components are NOT orthogonal"))
    cpr.append(dict(component="identity", quantity="prefilter exact match (all participants)", value=float(decomp.prefilter_exact_match.astype(bool).mean()),
                    cohort="449", source_id="S5B_DECOMP", note="fraction of participants"))
    for rep in ["F", "M", "G8"]:
        r = isumm.set_index("representation").loc[rep]
        lab = "B (= G8)" if rep == "G8" else rep
        for col in ["within_signed_agreement", "across_voxel_signed_agreement", "regional_signed_agreement", "signed_rms_retention",
                    "between_person_variance_retention", "normalized_disagreement", "opposite_subset_fidelity", "paired_accuracy_matched389",
                    "paired_accuracy_449", "identification_gap"]:
            cpr.append(dict(component=lab, quantity=col, value=r[col], cohort="389" if "449" not in col else "449",
                            source_id="S2B_INTEGRATION", note="RMS ratios are relative amplitudes, not additive fractions" if "rms" in col else ""))
        for t in ("rest", "movie", "movie_minus_rest"):
            cpr.append(dict(component=lab, quantity=f"corrected regional fidelity ({t})", value=creg_val(rep, t)[0], cohort="449", source_id="COR_REGFID", note=""))
    for r in comp.itertuples():
        cpr.append(dict(component=f"{r.component_a} - {r.component_b}", quantity=f"{r.contrast_id} paired accuracy difference [adj CI {r.adj_low:.4f}, {r.adj_high:.4f}]",
                        value=r.paired_ordering_accuracy_difference, cohort="449", source_id="S5B_COMP", note=str(r.note)))
    h4_tc = h4c[h4c.table.astype(str).str.startswith("telescoping")]
    for r in h4_tc.itertuples():
        cpr.append(dict(component=f"historical {r.component}", quantity="within-participant Spearman (60, telescoping diagnostics)",
                        value=r.spearman_median, cohort="60", source_id="H4_COMPONENTS", note=f"relative amplitude {r.relative_amplitude_median:.3f}"))
    scomp = pd.DataFrame(cpr)
    check("F + M + B reconstruction identity (max abs < 1e-10)", float(decomp.decomposition_max_abs_float64.max()) < 1e-10,
          f"{float(decomp.decomposition_max_abs_float64.max()):.2e}")

    # boundary / normalization
    bn = []
    m = re.search(r"Compact baseline/boundary confirmation.*?\n\n+(\|.*?)(\n\n|\Z)", rep2b, re.S)
    strata = pd.DataFrame()
    if m:
        lines = [ln for ln in m.group(1).strip().splitlines() if ln.startswith("|") and not ln.startswith("|---")]
        hdr = [h.strip() for h in lines[0].strip("|").split("|")]
        strata = pd.DataFrame([[c.strip() for c in ln.strip("|").split("|")] for ln in lines[1:]], columns=hdr)
        for c in hdr[3:]:
            strata[c] = pd.to_numeric(strata[c])
        for r in strata.itertuples():
            bn.append(dict(cohort="389", analysis="interior / shell / baseline strata within C (Stage 2B §17)", representation=r.representation,
                           stratum=r.stratum, quantity="median within-participant signed Spearman", value=r.median_spearman,
                           detail=f"voxels {r.median_voxels:.0f}; disagreement ms {r.median_disagreement_ms:.4f}; nrmse {r.median_nrmse:.4f}",
                           source_id="S2B_REPORT"))
    check("boundary strata parsed from Stage 2B report", len(strata) == 16, f"{len(strata)} rows")
    for r in rc[rc.family == "A_support_restriction"].itertuples():
        bn.append(dict(cohort="389", analysis="G0m vs G0 (support restriction, family A)", representation="G0m - G0", stratum=f"{r.level} {r.map}",
                       quantity=f"{r.endpoint} difference [adj {r.adj_low:.4f}, {r.adj_high:.4f}]", value=r.difference, detail=r.classification,
                       source_id="S2B_CONTRASTS"))
    for k in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        q = s3d["quantities"][k]
        dfn = s3dp[s3dp.contrast == k].definition.iloc[0]
        bn.append(dict(cohort="60", analysis="Stage 3 diagnostics", representation=k, stratum="-", quantity=dfn[:160],
                       value=q["estimate"], detail=f"Bonferroni CI [{q['bonferroni_ci'][0]:.3f}, {q['bonferroni_ci'][1]:.3f}]; rule: {s3d['rules'].get({'C1':'tail','C2':'normalization','C3':'boundary','C4':'global'}.get(k,''), '-')}",
                       source_id="S3D_DECISION"))
    for r in s3nc.itertuples():
        bn.append(dict(cohort="60", analysis="Stage 3 normalization robustness", representation=r.contrast, stratum="-", quantity=r.definition[:160],
                       value=r.estimate, detail=f"Bonferroni CI [{r.bonferroni_ci_low:.4f}, {r.bonferroni_ci_high:.4f}]; {r.label}", source_id="S3N_CONTRASTS"))
    q = h4b[(h4b.strategy == "chronological") & (h4b.config == "N0") & (h4b.stratum == "shell")]
    if len(q):
        bn.append(dict(cohort="60", analysis="boundary share (N0 chronological)", representation="shell", stratum="shell",
                       quantity="share of total squared disagreement in the boundary shell", value=float(q.share_total_sq_disagreement.iloc[0]),
                       detail="independent (subset-specific) normalization N0", source_id="H4_BOUNDARY"))
    q = s3de[(s3de.strategy == "distributed") & (s3de["map"] == "signed") & (s3de.top_fraction == 0.01)]
    if len(q):
        bn.append(dict(cohort="60", analysis="extreme-value influence", representation="top 1% voxels", stratum="-",
                       quantity="share of signed split-half covariance from the 1% most extreme voxels", value=float(q.covariance_share_median.iloc[0]),
                       detail="distributed subsets", source_id="S3D_EXTREME"))
    bn.append(dict(cohort="60", analysis="production baseline audit", representation="production", stratum="-",
                   quantity="median participant fraction of production voxels with baseline < 10% of positive median",
                   value=s3n["evidence"]["production_frac_below_10pct_median"], detail=f"normalization outcome {s3n.get('supported')}", source_id="S3N_DECISION"))
    bnorm = pd.DataFrame(bn)
    bnorm["caveat"] = "boundary-associated information is not necessarily neural; shared normalization gains reflect shared preprocessing"

    # fidelity
    fr = []
    for r in fid.itertuples():
        fr.append(dict(representation=r.representation, target=r.target, comparison=r.comparison, measure="voxel Pearson (median)", value=r.pearson_median,
                       centered_rms_ratio=r.centered_rms_ratio_median, nrmse=r.nrmse_median, support_median=r.support_median, source_id="S5B_FIDELITY"))
    for r in creg.itertuples():
        fr.append(dict(representation=r.representation, target=r.target, comparison=r.comparison, measure="corrected regional-mean Pearson (median)",
                       value=r.regional_mean_pearson_corrected_median, centered_rms_ratio=r.regional_rms_ratio_median_corrected_median,
                       nrmse=np.nan, support_median=r.regions_corrected_median, source_id="COR_REGFID"))
    for r in opp.itertuples():
        if r.measure in ("processed_vs_original_opposite_pearson", "processed_vs_processed_pearson", "original_vs_original_pearson"):
            fr.append(dict(representation=r.representation, target=r.map, comparison="opposite temporal subset (389)", measure=r.measure,
                           value=r.median, centered_rms_ratio=np.nan, nrmse=np.nan, support_median=np.nan, source_id="S2B_OPPOSITE"))
    for r in n1.itertuples():
        fr.append(dict(representation=f"historical N1 FWHM {int(r.fwhm)}", target="signed", comparison="opposite subset (60)",
                       measure="processed vs original opposite Pearson", value=r.fidelity_opposite_pearson, centered_rms_ratio=np.nan,
                       nrmse=np.nan, support_median=np.nan, source_id="H4_SCALE"))
    sfid = pd.DataFrame(fr)
    sfid["caveat"] = "fidelity to G0m is not biological ground truth; comparison types are not interchangeable"
    check("no superseded regional fidelity columns in fidelity outputs",
          not any(c.startswith("regional_mean_pearson_original") or c.startswith("regional_rms_ratio_median_median") for c in sfid.columns), "")

    fsr = []
    for r in fsc.itertuples():
        fsr.append(dict(downsampled=r.downsampled, matched_gaussian=r.matched_gaussian, spacing_mm=r.target_spacing_mm, prefilter_fwhm_mm=r.prefilter_fwhm_mm,
                        downsampled_paired_accuracy=r.downsampled_paired_accuracy, gaussian_paired_accuracy=r.gaussian_paired_accuracy,
                        difference=r.difference, adj_two_sided_low=r.adj_two_sided_low, adj_two_sided_high=r.adj_two_sided_high,
                        adjusted_one_sided_lower=r.adjusted_one_sided_lower,
                        classification="PASS" if "PASS" in str(r.noninferiority_vs_prefilter).upper() else "not established",
                        full_grid_reduction=r.full_grid_compression, source_id="S5B_FS"))
    fsamp = pd.DataFrame(fsr)
    c2 = rc[rc.family.str.startswith("C_sampling")]
    for r in c2.itertuples():
        fsamp = pd.concat([fsamp, pd.DataFrame([dict(downsampled="D8", matched_gaussian="G12", spacing_mm=8, prefilter_fwhm_mm=12,
                                                     difference=r.difference, adj_two_sided_low=r.adj_low, adj_two_sided_high=r.adj_high,
                                                     classification=f"reliability {r.endpoint} ({r.level} {r.map}, {r.family}): {r.classification}",
                                                     source_id="S2B_CONTRASTS")])], ignore_index=True)
    fsamp["caveat"] = "D_s equals G_FWHM exactly at the sampled lattice; agreement there is not independent evidence"

    # ---------------- 13. historical vs confirmation ----------------
    hc = hist.copy()
    hc["source_id"] = "S2B_HIST"
    extra = []
    for fw, rep in [(4, "G4"), (8, "G8")]:
        h = n1[n1.fwhm == fw].iloc[0]
        r = isumm.set_index("representation").loc[rep]
        extra.append(dict(quantity=f"within-participant signed agreement at FWHM {fw}", representation=f"60: N1 FWHM {fw}; 389: {rep}",
                          historical_60=h.spearman, historical_n=60, confirmation=r.within_signed_agreement, confirmation_n=389,
                          note="different normalization (N1 vs production PSC-SD) and support; descriptive juxtaposition only", source_id="H4_SCALE+S2B_INTEGRATION"))
        extra.append(dict(quantity=f"across-person voxel agreement at FWHM {fw}", representation=f"60: N1 FWHM {fw}; 389: {rep}",
                          historical_60=h.across_participant_voxel_spearman, historical_n=60, confirmation=r.across_voxel_signed_agreement,
                          confirmation_n=389, note="different normalization and support; descriptive", source_id="H4_SCALE+S2B_INTEGRATION"))
    hc = pd.concat([hc, pd.DataFrame(extra)], ignore_index=True)

    # ---------------- 14. decision matrix, claims, limitations, families ----------------
    I = isumm.set_index("representation")
    dm = [
        dict(use_case="compact representation", representation="D8", reliability=f"within signed {I.loc['D8','within_signed_agreement']:.3f}; across {I.loc['D8','across_voxel_signed_agreement']:.3f}",
             spatial_fidelity=f"direct-sampled signed Pearson {fid_val('D8','movie_minus_rest')[0]:.3f}; corrected regional {creg_val('D8','movie_minus_rest')[0]:.3f} (60 regions)",
             condition_information=f"449 {I.loc['D8','paired_accuracy_449']:.3f}; NI vs G0m PASS (adj lower {ni.set_index('processed').loc['D8','adjusted_one_sided_lower']:+.4f})",
             individual_differences=f"between-person variance retained {I.loc['D8','between_person_variance_retention']:.3f}; identification {I.loc['D8','identification_accuracy']:.3f}",
             compactness="60.94x full-grid; ~65x valid-sample vs shared mask", clinical_utility="not evaluated",
             recommended_role="candidate primary compact representation for the PROPOSED benchmark", principal_caveat="~3/4 of between-person variance removed; equals G12 at lattice"),
        dict(use_case="broad native-grid representation", representation="G12", reliability=f"within signed {I.loc['G12','within_signed_agreement']:.3f}; across {I.loc['G12','across_voxel_signed_agreement']:.3f}",
             spatial_fidelity=f"signed Pearson {fid_val('G12','movie_minus_rest')[0]:.3f}; corrected regional {creg_val('G12','movie_minus_rest')[0]:.3f}",
             condition_information=f"449 {I.loc['G12','paired_accuracy_449']:.3f}; mechanically selected Gaussian (NI PASS)",
             individual_differences=f"between-person variance retained {I.loc['G12','between_person_variance_retention']:.3f}",
             compactness="no sample reduction (native 2 mm grid)", clinical_utility="not evaluated",
             recommended_role="native-grid broad-scale comparator", principal_caveat="smoothing gains may partly reflect spatial autocorrelation and attenuation"),
        dict(use_case="anatomical summary", representation="A4 (corrected)", reliability="feature reliability not evaluated (regional reliability endpoint is not A4 feature reliability)",
             spatial_fidelity="regional summary by construction", condition_information=f"449 {a4c:.3f}; permutation p = {cperm.p_value.iloc[0]:.4f}",
             individual_differences="not evaluated", compactness="63 regions (up to 126 features)", clinical_utility="not evaluated",
             recommended_role="anatomical reference", principal_caveat="C3 (A5 vs A4) inconclusive"),
        dict(use_case="original reference", representation="G0 / G0m", reliability=f"within signed {I.loc['G0m','within_signed_agreement']:.3f}; across {I.loc['G0m','across_voxel_signed_agreement']:.3f}",
             spatial_fidelity="reference (1.0 by definition)", condition_information=f"449 G0 {I.loc['G0','paired_accuracy_449']:.3f}, G0m {I.loc['G0m','paired_accuracy_449']:.3f}",
             individual_differences="full between-person variance (reference)", compactness="none", clinical_utility="indirect (Stage 6 PSC-SD models use related maps)",
             recommended_role="reference; G0m is the matched-support primary reference", principal_caveat="boundary/low-baseline voxels carry disproportionate disagreement"),
        dict(use_case="fine-scale complementary", representation="F", reliability=f"within signed {I.loc['F','within_signed_agreement']:.3f}; across {I.loc['F','across_voxel_signed_agreement']:.3f}",
             spatial_fidelity=f"corrected regional signed {creg_val('F','movie_minus_rest')[0]:.3f}", condition_information=f"449 {I.loc['F','paired_accuracy_449']:.3f} (F - G0m {comp[comp.component_a=='F'].paired_ordering_accuracy_difference.iloc[0]:+.3f})" if (comp.component_a == 'F').any() else "see component table",
             individual_differences=f"between-person variance retained {I.loc['F','between_person_variance_retention']:.3f}", compactness="none",
             clinical_utility="not evaluated", recommended_role="complementary diagnostic; not a stand-alone candidate",
             principal_caveat="reproducible but less reliable; may contain non-neural structure"),
        dict(use_case="new multiscale clinical candidate", representation="none", reliability="-", spatial_fidelity="-", condition_information="-",
             individual_differences="-", compactness="-", clinical_utility="not established", recommended_role="no new multiscale clinical candidate has been established",
             principal_caveat="no controlled clinical scale comparison exists"),
    ]
    dmat = pd.DataFrame(dm)

    nisel = ni.set_index("processed")
    claims = [
        (1, "Gaussian filtering increases within-participant split-half signed agreement relative to G0m.", "supported under design",
         "Stage 2B family B P3 (Bonferroni)", f"G12 - G0m P3 {rc[(rc.contrast=='G12 - G0m')&(rc.endpoint=='P3')].difference.iloc[0]:+.3f}", "within-session split-half, not test-retest"),
        (2, "Gaussian filtering increases across-person voxel agreement for signed change.", "supported under design",
         "Stage 2B family B P6", f"G12 - G0m P6 {rc[(rc.contrast=='G12 - G0m')&(rc.endpoint=='P6')].difference.iloc[0]:+.3f}", "spatial autocorrelation contributes"),
        (3, "Reliability gains coincide with large attenuation: disagreement variance falls ~50-fold (median ratio; ~25-fold total) while between-person variance falls ~4-fold.",
         "descriptively supported", "Stage 2B between-participant variance (derived)", f"G12 error ratio median {I.loc['G12','error_variance_ratio_median']:.4f}, between {I.loc['G12','between_person_variance_retention']:.4f}",
         "fold changes are derived descriptive quantities"),
        (4, "The variation removed by smoothing is noise.", "unsupported", "no ground truth", "removed component F is reproducible (within signed %.3f)" % I.loc['F', 'within_signed_agreement'],
         "equally, it is not established that the removed variation is neural"),
        (5, "G12 and D8 are noninferior to G0m for paired ordering (margin 0.03).", "supported under design", "Stage 5B NI (9, one-sided Bonferroni, 20,000 bootstrap)",
         f"adj lower G12 {nisel.loc['G12','adjusted_one_sided_lower']:+.4f}, D8 {nisel.loc['D8','adjusted_one_sided_lower']:+.4f}", "noninferiority is not equivalence"),
        (6, "Downsampling after matched filtering does not lose paired-ordering information (D8 vs G12).", "supported under design",
         "Stage 5B filtering-vs-sampling (3)", f"D8 - G12 {fsc[fsc.downsampled=='D8'].difference.iloc[0]:+.4f}, adj lower {fsc[fsc.downsampled=='D8'].adjusted_one_sided_lower.iloc[0]:+.4f}",
         "exact equality at sampled coordinates is not independent evidence"),
        (7, "D6 is noninferior to G9.", "inconclusive", "Stage 5B filtering-vs-sampling", f"adj lower {fsc[fsc.downsampled=='D6'].adjusted_one_sided_lower.iloc[0]:+.4f}", "not established; not shown inferior"),
        (8, "Corrected anatomical regional summaries (A4) carry strong condition information.", "supported under design",
         "corrected A4 permutation test", f"A4 {a4c:.3f}; p = {cperm.p_value.iloc[0]:.4f}", "200 permutations; p resolution 0.005"),
        (9, "Voxel-level images add condition information beyond regional summaries (A5 vs A4, C3).", "inconclusive", "corrected C3",
         f"{ccon[ccon.contrast=='C3'].difference.iloc[0]:+.3f} [{ccon[ccon.contrast=='C3'].adj_ci_low.iloc[0]:+.3f}, {ccon[ccon.contrast=='C3'].adj_ci_high.iloc[0]:+.3f}]",
         "neither superiority nor equivalence"),
        (10, "Within-stratum spatial arrangement contributes to condition information (A5 vs A6 shuffle, C4).", "supported under design", "corrected C4",
         f"{ccon[ccon.contrast=='C4'].difference.iloc[0]:+.3f} [{ccon[ccon.contrast=='C4'].adj_ci_low.iloc[0]:+.3f}, {ccon[ccon.contrast=='C4'].adj_ci_high.iloc[0]:+.3f}]",
         "shuffling (63 regions + outside-atlas stratum) does not remove only fine-scale neural information"),
        (11, "Compact representations transfer across sites without loss relative to G0m.", "requires benchmark", "Stage 5B descriptive cross-site criterion",
         "G12/D8 RU→CBIC -0.027, CBIC→RU +0.053 (descriptive)", "no formal cross-site noninferiority; asymmetric; threshold portability limited"),
        (12, "Participant identity is preserved across representations.", "descriptively supported", "Stage 2B identification",
         f"accuracy {min(I.identification_accuracy):.3f}-{max(I.identification_accuracy):.3f}", "ceiling; not evidence of clinically relevant traits"),
        (13, "Multiscale representations improve psychopathology prediction.", "unsupported", "Stage 6 retained models", "no controlled scale comparison exists",
         "condition information does not establish clinical utility"),
        (14, "D8 will retain its development-cohort noninferiority in an independent cohort.", "requires benchmark", "PROPOSED benchmark", "-", "reserve untouched for model evaluation"),
    ]
    claims_df = pd.DataFrame(claims, columns=["claim_id", "claim", "classification", "evidence_basis", "key_values", "qualification"])
    check("claims registry: 14 claims with valid classes", len(claims_df) == 14 and claims_df.classification.isin(
        ["supported under design", "descriptively supported", "inconclusive", "unsupported", "requires benchmark"]).all(), "")

    lims = [
        ("reliability", "Within-session distributed split-half; not test-retest; temporal autocorrelation shared between halves."),
        ("reliability", "Smoothing increases spatial autocorrelation; agreement gains partly reflect attenuation of independent fine-scale variation."),
        ("fidelity", "Fidelity is measured against G0m, which is itself noisy; it is not biological ground truth."),
        ("fidelity", "native_common_support, direct_sampled_coordinates and reconstructed native-grid fidelity are different quantities."),
        ("sampling", "D_s equals G_FWHM exactly at sampled coordinates; D8-vs-G12 agreement is not independent evidence."),
        ("condition", "Rest vs Movie is a single, strong contrast; strong condition information does not generalize to subtler contrasts or clinical traits."),
        ("condition", "Matched-389 discrimination uses out-of-fold development predictions; development cohort was used for all selection."),
        ("condition", "Noninferiority (margin 0.03) is not equivalence; G12 was mechanically selected as the largest passing FWHM (selection-conditional)."),
        ("cross-site", "Only two sites; asymmetric transfer; fixed-threshold metrics are not portable; no formal cross-site noninferiority."),
        ("individual differences", "Identification at ceiling; stable patterns may reflect anatomy, vasculature or motion rather than neural traits."),
        ("boundary", "Boundary and low-baseline voxels contribute disproportionate disagreement; boundary-associated information is not necessarily neural."),
        ("atlas", "Stage 5A/5B anatomical results were corrected (C-order atlas, job 9894342); superseded values appear only in the correction table."),
        ("cohort", "The 60 historical participants informed design choices; the 389 is nonoverlapping but part of the development cohort, not untouched."),
        ("clinical", "Stage 6 retained models are not a controlled spatial-scale comparison; small R²; not refit here."),
        ("benchmark", "Reserve images were preprocessed and integrity-checked earlier and ISC maps were computed for 108 reserve participants; the reserve is untouched for model evaluation but not pristine at the preprocessing level."),
        ("statistics", "No new confirmatory tests were performed in Stage 7A; derived fold changes and juxtapositions are descriptive."),
    ]
    lims_df = pd.DataFrame([dict(limitation_id=f"L{i+1:02d}", domain=d, limitation=t) for i, (d, t) in enumerate(lims)])

    fam_rows = []
    for (f, ep), gq in rc.groupby(["family", "endpoint"]):
        fam_rows.append(dict(family=f"Stage 2B {f} / {ep}", stage="2B", size=int(gq.family_size.iloc[0]) if pd.notna(gq.family_size.iloc[0]) else np.nan, correction="Bonferroni (two-sided)" if pd.notna(gq.family_size.iloc[0]) else "none recorded (continuity/descriptive)",
                             replicates=int(gq.replicates.iloc[0]) if pd.notna(gq.replicates.iloc[0]) else np.nan, primary=str(gq.primary.iloc[0]), status="closed (completed)", source_id="S2B_CONTRASTS"))
    fam_rows += [
        dict(family="Stage 5A corrected C1-C6", stage="5A", size=6, correction="Bonferroni", replicates=5000, primary="True", status="closed (corrected 9894342)", source_id="COR_CONTRASTS"),
        dict(family="Stage 5A A4 permutation", stage="5A", size=1, correction="none", replicates=int(cperm.n_permutations.iloc[0]), primary="True", status="closed (corrected)", source_id="COR_PERM"),
        dict(family="Stage 5B primary noninferiority NI1-NI9 vs G0m", stage="5B", size=9, correction="one-sided Bonferroni", replicates=int(ni.n_boot.iloc[0]), primary="True", status="closed", source_id="S5B_NI"),
        dict(family="Stage 5B filtering vs sampling", stage="5B", size=int(fsc.family_size.iloc[0]), correction="one-sided Bonferroni", replicates=int(ni.n_boot.iloc[0]), primary="secondary", status="closed", source_id="S5B_FS"),
        dict(family="Stage 5B spatial components SC1-SC6", stage="5B", size=int(comp.family_size.iloc[0]), correction="Bonferroni", replicates=int(ni.n_boot.iloc[0]), primary="secondary", status="closed", source_id="S5B_COMP"),
        dict(family="Stage 2B secondary noninferiority vs G0", stage="2B", size=int(g0ni.family_size.iloc[0]), correction="one-sided Bonferroni", replicates=int(g0ni.n_boot.iloc[0]), primary="False (secondary)", status="closed", source_id="S2B_G0NI"),
        dict(family="Stage 3 diagnostics C1-C6 (60)", stage="3", size=6, correction="Bonferroni", replicates=5000, primary="historical", status="closed", source_id="S3D_DECISION"),
        dict(family="Stage 3 normalization R1-R6 (60)", stage="3", size=6, correction="Bonferroni", replicates=5000, primary="historical", status="closed", source_id="S3N_CONTRASTS"),
        dict(family="Stage 7A derived quantities (fold changes, juxtapositions)", stage="7A", size=0, correction="none - descriptive only", replicates=0, primary="no", status="descriptive", source_id="-"),
        dict(family="Stage 7A independent bootstrap re-check", stage="7A", size=len(nich), correction="as source", replicates=N_BOOT_CHECK, primary="no (verification)", status="verification only", source_id="-"),
        dict(family="PROPOSED benchmark: D8 vs G0m, G12 vs G0m, D8 vs G12", stage="7B (proposed)", size=3, correction="one-sided Bonferroni (α = 0.05/3)", replicates=20000, primary="True", status=PROPOSED, source_id="-"),
    ]
    fams = pd.DataFrame(fam_rows)

    # ---------------- 15. figures ----------------
    log("figures")
    figsrc = []
    COL = {"original": "#5f5f5f", "Gaussian": "#257de0", "downsampled": "#f47230", "component": "#00b894", "anatomical": "#6a4ce2"}
    famof = lambda r: ("original" if r in ("G0", "G0m") else "downsampled" if r.startswith("D") else "component" if r in ("F", "M", "B") else
                       "anatomical" if r.startswith("A") else "Gaussian")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "savefig.dpi": 200})

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(DEST7 / "figures" / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)

    def S(fig_, panel, series, x, y, lo=np.nan, hi=np.nan, label=""):
        figsrc.append(dict(figure=fig_, panel=panel, series=series, x=x, y=y, lo=lo, hi=hi, label=label))

    def box(ax, x, y, w, h, text, fc="#f4f4f4"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec="#888888", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, wrap=True)

    # Fig 1 methodology
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    stages = [("Stage 1-4\nhistorical 60\nrepresentation audit,\nreliability, normalization,\nspatial scale", 0.01),
              ("Stage 2B\nconfirmation 389\nsplit-half reliability,\nvariance, identification", 0.21),
              ("Stage 5A/5B (+ 9894342)\ndevelopment 449\nnested-CV Rest vs Movie,\nNI vs G0m, cross-site", 0.41),
              ("Stage 6\n449 / 425\n9 retained clinical\nmodels (not refit)", 0.61),
              ("Stage 7A\nresult-level integration\n6 separate dimensions;\nno composite score", 0.81)]
    for t, x in stages:
        box(ax, x, 0.45, 0.18, 0.42, t)
    for x in (0.19, 0.39, 0.59, 0.79):
        ax.annotate("", xy=(x + 0.02, 0.66), xytext=(x, 0.66), arrowprops=dict(arrowstyle="->", color="#666666"))
    box(ax, 0.81, 0.05, 0.18, 0.3, f"Stage 7B (PROPOSED)\nreserve 121 (ISC 108)\nlocked benchmark\nAWAITING APPROVAL", fc="#fff4e6")
    ax.annotate("", xy=(0.9, 0.35), xytext=(0.9, 0.45), arrowprops=dict(arrowstyle="->", color="#666666", ls="--"))
    box(ax, 0.01, 0.05, 0.75, 0.3, "Dimensions kept separate: reliability · spatial fidelity · condition informativeness · individual-difference preservation · compactness · clinical utility\n"
        "Source: production PSC-SD maps (91×109×91, 2 mm). Common support C; mask-aware Gaussian G2–G12; D4/D6/D8 sampled from G6/G9/G12; F = G0m−G4, M = G4−G8, B = G8.", fc="#eef5fd")
    ax.set_title("Figure 1. Methodological overview (cohorts are reported separately)", loc="left", fontsize=10)
    save(fig, "fig1_methodology")
    for t, x in stages:
        S("fig1", "schematic", "stage", x, np.nan, label=t.replace("\n", " "))

    # Fig 2 hierarchy schematic
    fig, ax = plt.subplots(figsize=(10, 4.5)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.02, 0.42, 0.12, 0.16, "G0\nshared mask")
    box(ax, 0.2, 0.42, 0.12, 0.16, "G0m\ncommon support C")
    ax.annotate("", xy=(0.2, 0.5), xytext=(0.14, 0.5), arrowprops=dict(arrowstyle="->"))
    gx = [("G2", 0.38), ("G4", 0.48), ("G6", 0.58), ("G8 = B", 0.68), ("G9", 0.78), ("G12", 0.88)]
    for t, x in gx:
        box(ax, x, 0.62, 0.09, 0.12, t, fc="#e3effc")
    ax.text(0.63, 0.78, "mask-aware Gaussian (FWHM mm), same 2 mm grid", ha="center", fontsize=8)
    ax.annotate("", xy=(0.38, 0.68), xytext=(0.32, 0.54), arrowprops=dict(arrowstyle="->"))
    for t, x, src in [("D4 (4 mm)\n46×55×46", 0.58, 0.625), ("D6 (6 mm)\n31×37×31", 0.78, 0.825), ("D8 (8 mm)\n23×28×23", 0.88, 0.925)]:
        box(ax, x, 0.3, 0.1, 0.14, t, fc="#fde9dd")
        ax.annotate("", xy=(src, 0.44), xytext=(src, 0.62), arrowprops=dict(arrowstyle="->", color="#f47230"))
    for t, x in [("F = G0m − G4", 0.22), ("M = G4 − G8", 0.36)]:
        box(ax, x, 0.08, 0.12, 0.12, t, fc="#ddf5ef")
    ax.text(0.5, 0.13, "F + M + B = G0m exactly (components not orthogonal)", fontsize=8)
    ax.text(0.02, 0.92, f"Existing illustration (not regenerated): {SRC['FIG_S5B_EXAMPLES'][3]}", fontsize=7, color="#555555")
    ax.set_title("Figure 2. Representation hierarchy (schematic; no new images generated)", loc="left", fontsize=10)
    save(fig, "fig2_representation_hierarchy")
    for rep in REPS13:
        S("fig2", "schematic", famof(rep), np.nan, np.nan, label=rep)

    # Fig 3 central trade-off
    OFFS = [{"G0m": (6, -11), "G12": (-50, 6), "G8": (6, -4)},
            {"D8": (7, 2), "G12": (-28, -2), "G8": (7, -12), "G0m": (6, -11)},
            {"D8": (7, -12), "G12": (-28, 4), "G0m": (6, -11)}]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for rep in REPS8:
        r = I.loc[rep]
        c = COL[famof(rep)]
        lo_, hi_ = ci_parse(ir.loc[rep, "within_signed_ci"])
        axs[0].errorbar(r.between_person_variance_retention, r.within_signed_agreement, yerr=[[r.within_signed_agreement - lo_], [hi_ - r.within_signed_agreement]],
                        fmt="o", ms=8, color=c, mec="white", mew=1.5)
        if rep != "D8":  # D8 coincides with G12 in panel A (labelled jointly)
            axs[0].annotate("G12 ≈ D8" if rep == "G12" else rep, (r.between_person_variance_retention, r.within_signed_agreement), xytext=OFFS[0].get(rep, (5, 4)), textcoords="offset points", fontsize=8)
        S("fig3", "A", rep, r.between_person_variance_retention, r.within_signed_agreement, lo_, hi_, "x between-person variance retention; y within signed agreement")
        axs[1].errorbar(r.between_person_variance_retention, r.paired_accuracy_matched389,
                        yerr=[[r.paired_accuracy_matched389 - ci_parse(ir.loc[rep, 'matched_cohort_ci'])[0]], [ci_parse(ir.loc[rep, 'matched_cohort_ci'])[1] - r.paired_accuracy_matched389]],
                        fmt="o", ms=8, color=c, mec="white", mew=1.5)
        axs[1].annotate(rep, (r.between_person_variance_retention, r.paired_accuracy_matched389), xytext=OFFS[1].get(rep, (5, 4)), textcoords="offset points", fontsize=8)
        S("fig3", "B", rep, r.between_person_variance_retention, r.paired_accuracy_matched389, *ci_parse(ir.loc[rep, 'matched_cohort_ci']), "x between-person variance retention; y paired accuracy (389)")
        axs[2].plot(r.opposite_subset_fidelity, r.within_signed_agreement, "o", ms=8, color=c, mec="white", mew=1.5)
        axs[2].annotate(rep, (r.opposite_subset_fidelity, r.within_signed_agreement), xytext=OFFS[2].get(rep, (5, 4)), textcoords="offset points", fontsize=8)
        S("fig3", "C", rep, r.opposite_subset_fidelity, r.within_signed_agreement, label="x opposite-subset fidelity; y within signed agreement")
    for a in axs[:2]:
        a.set_xscale("log"); a.set_xlabel("between-person variance retained vs G0m (log)")
    axs[0].set_ylabel("within-participant signed split-half agreement")
    axs[1].set_ylabel("paired ordering accuracy (matched 389, OOF)")
    axs[2].set_xlabel("opposite-subset fidelity (signed Pearson)"); axs[2].set_ylabel("within-participant signed agreement")
    for a, t in zip(axs, "ABC"):
        a.set_title(t, loc="left", fontweight="bold")
    fig.suptitle("Figure 3. Central trade-off on the matched 389: reliability and condition information rise as between-person variance and fidelity fall", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig3_central_tradeoff")

    # Fig 4 compactness and filtering vs sampling
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    order = ["G0", "G0m", "D4", "D6", "D8"]
    cc = compr.set_index("representation").loc[order]
    xpos = np.arange(len(order))
    axs[0].bar(xpos - 0.2, cc.full_grid_voxels, 0.38, color="#257de0", label="full-grid voxels")
    axs[0].bar(xpos + 0.2, cc.median_valid, 0.38, color="#f47230", label="valid samples (median)")
    axs[0].set_yscale("log"); axs[0].set_xticks(xpos, order); axs[0].legend(frameon=False)
    for i, r in enumerate(cc.itertuples()):
        axs[0].text(i - 0.2, r.full_grid_voxels * 1.15, f"{r.full_grid_compression_measured:.2f}×", ha="center", fontsize=7)
        axs[0].text(i + 0.2, r.median_valid * 1.15, f"{r.valid_compression_vs_shared_mask_median:.1f}×", ha="center", fontsize=7)
        S("fig4", "A", r.Index, r.full_grid_voxels, r.median_valid, label=f"full-grid {r.full_grid_compression_measured:.3f}x; valid {r.valid_compression_vs_shared_mask_median:.2f}x")
    axs[0].set_ylabel("spatial samples (log; not file size)")
    axs[0].set_title("A  spatial-sample reduction", loc="left", fontweight="bold")
    for i, r in enumerate(fsc.itertuples()):
        axs[1].plot([i - 0.1], [r.gaussian_paired_accuracy], "o", color="#257de0", ms=8)
        axs[1].plot([i + 0.1], [r.downsampled_paired_accuracy], "s", color="#f47230", ms=8)
        cls = "PASS" if "PASS" in str(r.noninferiority_vs_prefilter).upper() else "not established"
        axs[1].text(i, min(r.gaussian_paired_accuracy, r.downsampled_paired_accuracy) - 0.006, f"Δ {r.difference:+.4f}\nadj. lower {r.adjusted_one_sided_lower:+.4f}\n{cls}", ha="center", va="top", fontsize=7)
        S("fig4", "B", f"{r.downsampled} vs {r.matched_gaussian}", r.gaussian_paired_accuracy, r.downsampled_paired_accuracy, label=cls)
    axs[1].set_xticks(range(len(fsc)), [f"{a}\nvs {b}" for a, b in zip(fsc.downsampled, fsc.matched_gaussian)])
    axs[1].set_ylabel("paired ordering accuracy (449)"); axs[1].set_ylim(0.87, 0.94)
    axs[1].plot([], [], "o", color="#257de0", label="Gaussian prefilter"); axs[1].plot([], [], "s", color="#f47230", label="downsampled")
    axs[1].legend(frameon=False, loc="upper left")
    axs[1].set_title("B  filtering vs sampling", loc="left", fontweight="bold")
    fig.suptitle("Figure 4. Compactness: D8 = 60.94× full-grid reduction (23×28×23); equality at sampled coordinates is not independent evidence", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig4_compactness")

    # Fig 5 noninferiority forest
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax_, tab, title, col in [(axs[0], ni, "A  PRIMARY: vs G0m (Stage 5B; 9 comparisons)", "processed"), (axs[1], g0ni, "B  SECONDARY: vs G0 (Stage 2B)", "processed")]:
        for i, r in enumerate(tab.itertuples()):
            y = len(tab) - i
            ax_.plot([r.adjusted_one_sided_lower, r.difference], [y, y], color="#257de0", lw=2)
            ax_.plot(r.difference, y, "o", color="#257de0", ms=7)
            ax_.plot(r.adjusted_one_sided_lower, y, "|", color="#191919", ms=12)
            ax_.text(0.072, y, f"{r.noninferiority}", fontsize=7, va="center")
            S("fig5", title[:1], getattr(r, col), r.difference, y, r.adjusted_one_sided_lower, np.nan, str(r.noninferiority))
        ax_.set_yticks(range(len(tab), 0, -1), tab[col])
        ax_.axvline(-MARGIN, color="#ec4647", ls="--", lw=1); ax_.axvline(0, color="#888888", lw=0.8)
        ax_.set_title(title, loc="left", fontweight="bold", fontsize=9); ax_.set_xlabel("difference in paired ordering accuracy")
        ax_.set_xlim(-0.05, 0.09)
    for a_ in axs:
        a_.text(-MARGIN, len(ni) + 0.45, " −0.03 margin", color="#ec4647", fontsize=7)
    fig.suptitle("Figure 5. Noninferiority: point difference and Bonferroni-adjusted one-sided lower bound (|); noninferiority is not equivalence", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig5_noninferiority")

    # Fig 6 corrected hierarchy
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    co = cperf.sort_values("paired_ordering_accuracy")
    for i, r in enumerate(co.itertuples()):
        axs[0].errorbar(r.paired_ordering_accuracy, i, xerr=[[r.paired_ordering_accuracy - r.paired_ordering_accuracy_ci_low], [r.paired_ordering_accuracy_ci_high - r.paired_ordering_accuracy]],
                        fmt="o", color="#6a4ce2" if r.config in ("A2", "A4", "A8", "A6s1", "A6s2", "A6s3") else "#5f5f5f", ms=6)
        S("fig6", "A", r.config, r.paired_ordering_accuracy, i, r.paired_ordering_accuracy_ci_low, r.paired_ordering_accuracy_ci_high, str(r.label))
    axs[0].set_yticks(range(len(co)), [f"{c}" for c in co.config]); axs[0].axvline(0.5, color="#888888", lw=0.8)
    axs[0].set_xlabel("paired ordering accuracy (corrected, 449)")
    axs[0].set_title("A  corrected Stage 5A configurations (purple: atlas-dependent)", loc="left", fontweight="bold", fontsize=9)
    pc_ = ccon[ccon.endpoint == "paired_ordering_accuracy"].drop_duplicates("contrast")
    for i, r in enumerate(pc_.itertuples()):
        y = len(pc_) - i
        axs[1].plot([r.adj_ci_low, r.adj_ci_high], [y, y], color="#257de0", lw=2); axs[1].plot(r.difference, y, "o", color="#257de0", ms=7)
        axs[1].text(r.adj_ci_high + 0.01, y, str(r.status), fontsize=7, va="center")
        S("fig6", "B", r.contrast, r.difference, y, r.adj_ci_low, r.adj_ci_high, f"{r.comparison}: {r.status}")
    axs[1].set_yticks(range(len(pc_), 0, -1), [f"{a} {b}" for a, b in zip(pc_.contrast, pc_.comparison)])
    axs[1].axvline(0, color="#888888", lw=0.8); axs[1].set_xlabel("difference (Bonferroni-adjusted 95% CI, 6 contrasts)")
    axs[1].set_title("B  primary contrasts C1–C6", loc="left", fontweight="bold", fontsize=9)
    fig.suptitle(f"Figure 6. Corrected condition-information hierarchy (A4 {a4c:.3f}; permutation p = {cperm.p_value.iloc[0]:.3f}; C3 inconclusive)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig6_condition_hierarchy")

    # Fig 7 cross-site
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    reps7 = ["G0", "G0m", "G4", "G8", "G12", "D8", "F", "M"]
    for k, (metric, lab) in enumerate([("paired_accuracy", "paired ordering accuracy"), ("balanced_accuracy_fixed_threshold", "balanced accuracy (fixed threshold 0.5)")]):
        for j, sc_ in enumerate(["RU_to_CBIC", "CBIC_to_RU"]):
            vals = [float(xsite[(xsite.representation == r) & (xsite.scheme == sc_)][metric].iloc[0]) for r in reps7]
            a4v = float(xsite[(xsite.representation == "A4 (corrected 5A)") & (xsite.scheme == sc_)][metric].iloc[0])
            xx = np.arange(len(reps7) + 1) + (j - 0.5) * 0.36
            axs[k].bar(xx, vals + [a4v], 0.34, color=["#257de0", "#f47230"][j], label=sc_.replace("_to_", "→"))
            for r, v in zip(reps7 + ["A4"], vals + [a4v]):
                S("fig7", "AB"[k], f"{r} {sc_}", r, v, label=metric)
        axs[k].set_xticks(np.arange(len(reps7) + 1), reps7 + ["A4\n(corr.)"]); axs[k].set_ylim(0, 1.0)
        axs[k].axhline(0.5, color="#888888", lw=0.8); axs[k].set_title(f"{'AB'[k]}  {lab}", loc="left", fontweight="bold", fontsize=9)
    axs[0].legend(frameon=False, loc="lower left"); axs[0].set_ylabel("held-out site")
    fig.suptitle("Figure 7. Cross-site transfer (descriptive; no formal cross-site noninferiority; threshold portability limited)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig7_cross_site")

    # Fig 8 individual differences
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for i, rep in enumerate(REPS8):
        r = I.loc[rep]; c = COL[famof(rep)]
        axs[0].bar(i, r.identification_accuracy, color=c); axs[1].bar(i, r.identification_gap, color=c); axs[2].bar(i, r.between_person_variance_retention, color=c)
        S("fig8", "A", rep, i, r.identification_accuracy); S("fig8", "B", rep, i, r.identification_gap); S("fig8", "C", rep, i, r.between_person_variance_retention)
    for a, t in zip(axs, ["A  identification accuracy (signed, within site)", "B  within − between similarity gap", "C  between-person variance retained vs G0m"]):
        a.set_xticks(range(len(REPS8)), REPS8); a.set_title(t, loc="left", fontweight="bold", fontsize=9)
    axs[0].set_ylim(0.9, 1.005)
    fig.suptitle("Figure 8. Individual differences: identification at ceiling; variance retention falls with scale (not evidence of clinically relevant traits)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig8_individual_differences")

    # Fig 9 fidelity and components
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    reps9 = ["G2", "G4", "G6", "G8", "G9", "G12", "D4", "D6", "D8", "F", "M"]
    for j, t in enumerate(["rest", "movie", "movie_minus_rest"]):
        vals = [fid_val(r, t)[0] for r in reps9]
        axs[0].plot(range(len(reps9)), vals, marker="os^"[j], ms=6, lw=1.5, color=["#257de0", "#f47230", "#00b894"][j], label=t)
        for r, v in zip(reps9, vals):
            S("fig9", "A", f"{r} {t}", r, v, label="voxel Pearson vs G0m (D: direct sampled)")
        rv = [creg_val(r, t)[0] for r in reps9]
        axs[1].plot(range(len(reps9)), rv, marker="os^"[j], ms=6, lw=1.5, color=["#257de0", "#f47230", "#00b894"][j], label=t)
        for r, v in zip(reps9, rv):
            S("fig9", "B", f"{r} {t}", r, v, label="corrected regional-mean Pearson vs G0m")
    for a, t in zip(axs, ["A  voxel fidelity vs G0m (Rest, Movie, signed change)", "B  corrected regional-mean fidelity vs G0m"]):
        a.set_xticks(range(len(reps9)), reps9); a.set_ylim(0, 1.05); a.legend(frameon=False, loc="lower left"); a.set_title(t, loc="left", fontweight="bold", fontsize=9)
    fig.suptitle("Figure 9. Spatial fidelity and components (fidelity to G0m is not biological ground truth; D8 regional uses 60 regions)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig9_fidelity_components")
    figsrc = pd.DataFrame(figsrc)
    nfig = len(list((DEST7 / "figures").glob("fig*.png")))
    check("figures 1-9 written as PNG and PDF", nfig == 9 and len(list((DEST7 / "figures").glob("fig*.pdf"))) == 9, f"{nfig} PNG")

    # ---------------- 16. benchmark protocol & freeze (PROPOSED) ----------------
    log("benchmark protocol (proposed)")
    z = 2.3940  # one-sided 0.05/3 normal quantile
    scen = []
    # development-derived discordance between D8 and G0m (descriptive scenario input)
    d_dev = (scores["D8"] - ref).values
    p_disc = float(np.mean(d_dev != 0))
    for n in (108, 121):
        for disc in (0.05, 0.10, 0.15, round(p_disc, 3)):
            for true_d in (0.0, 0.02, 0.04):
                sd = np.sqrt(max(disc - true_d ** 2, 1e-9))
                lb = true_d - z * sd / np.sqrt(n)
                scen.append(dict(n=n, discordant_pair_fraction=disc, assumed_true_difference=true_d, expected_adjusted_lower_bound=round(lb, 4),
                                 expected_classification="noninferior" if lb > -MARGIN else "inconclusive",
                                 basis="hypothetical normal approximation (paired scores in {0,0.5,1} approximated as ±1 discordance); not computed from reserve data"))
    scen = pd.DataFrame(scen)
    reserve_status = ("untouched for model training, selection and evaluation; reserve images were preprocessed and integrity-checked "
                      "(reserve_source_integrity_only audit) and ISC maps were computed for the 108 ISC-admitted reserve participants with "
                      "development-only references; reserve phenotypes were availability-checked only. Therefore independent of all model "
                      "performance but NOT pristine at the preprocessing level.")
    protocol = {
        "status": PROPOSED,
        "title": "Locked benchmark protocol for compact multiscale representations (Stage 7B)",
        "created_by_job": JOB,
        "authority": "None until explicitly approved by the user. No reserve data were accessed to write this proposal.",
        "cohorts": {"primary": {"definition": SRC["SPLIT_JSON"][3] + " ['reserve']", "n": len(reserve), "ids_sha256": roster_sha(reserve)},
                    "sensitivity": {"definition": "ISC-admitted reserve (plan.json eligible & benchmark_reserve)", "n": len(isc), "ids_sha256": roster_sha(isc), "nested_in_primary": isc <= reserve},
                    "independence_verified_from_metadata": {"overlap_with_development_449": len(reserve & s449), "overlap_with_development_488": len(reserve & dev488)},
                    "independence_status": reserve_status,
                    "eligibility": "reserve participants whose frozen Stage 2 PSC-SD Rest and Movie maps exist and pass the frozen Stage 2 QC and the Stage 5B support rule (C defined from the development cohort and applied unchanged); exclusions are counted and reported by reason and site; no replacement"},
        "representations": {"primary": ["G0m", "G12", "D8"], "reference": ["G0", "G4", "G8 (= B)", "A4 (corrected, C-order atlas)"],
                            "F_M": "not included (no justification for an independent-cohort claim; complementary diagnostics only)",
                            "generation": "Stage 7B would generate reserve representations with the frozen Stage 5B code and frozen support C after approval; Stage 7A generated none"},
        "training": {"data": "all 449 development participants; no reserve-based tuning, no reserve-based preprocessing statistics",
                     "voxel_representations": "L2 logistic regression (lbfgs) on PCA (fit on development only) with fixed k = 64, C = 10 (Stage 5B fixed-capacity results identical to selected; 5/5 folds selected upper k and C)",
                     "A4": {"proposed": "C = 1 (selected unanimously in all 5 nested folds and both cross-site fits of the corrected Stage 5A); no PCA",
                            "alternative_requiring_decision": "re-run the frozen Stage 5A inner-CV selection on the 449 deterministically",
                            "status": "DECISION REQUIRED — not invented"},
                     "seed": 20261208, "standardization": "as frozen in Stage 5B (training-only)"},
        "endpoint": {"primary": "paired ordering accuracy: per participant 1 if movie logit > rest logit, 0.5 if tied, 0 otherwise; averaged over eligible participants",
                     "secondary_descriptive": ["pooled paired ranking loss", "map-level AUROC", "balanced accuracy at 0.5 (portability only)", "per-site paired accuracy"]},
        "statistics": {"family": ["D8 vs G0m", "G12 vs G0m", "D8 vs G12"], "hypothesis": "one-sided noninferiority, margin 0.03 (difference > -0.03)",
                       "multiplicity": "Bonferroni, alpha = 0.05/3 one-sided", "bootstrap": "20,000 site-stratified participant bootstrap replicates, paired, linear quantiles",
                       "bootstrap_seed": 20266208, "ties": "0.5 per participant", "missing": "participants lacking either map excluded before analysis (reported); no imputation",
                       "decision": "noninferior if adjusted one-sided lower bound > -0.03; otherwise INCONCLUSIVE (not 'inferior' unless the upper bound is also below -0.03)",
                       "no_superiority_claim": "superiority is not tested", "sensitivity": "repeat on ISC-admitted 108; reference representations descriptive only"},
        "precision": "hypothetical sample-size scenarios only (table in benchmark_protocol_proposed.md); no reserve data used",
        "prohibited": ["any access to reserve outcomes", "re-tuning after viewing reserve results", "adding representations after unblinding", "composite scores"],
    }
    freeze = {
        "status": PROPOSED, "created_by_job": JOB,
        "source_representation": "processed/variability_sd/sub-<ID>/{rest_sd,movie_sd,shared_mask}.nii.gz (Stage 2 PSC-SD, frozen)",
        "support": "common support C = shared mask AND mask-aware Gaussian kernel mass >= 0.5 at all scales (Stage 5B)",
        "gaussian": "sigma = FWHM / sqrt(8 ln 2); truncate 4 SD; mask-aware normalization; minimum kernel mass 0.5",
        "downsampling": "D_s = G_FWHM sampled at C[::s,::s,::s], origin (0,0,0), affine A·diag(s,s,s,1); D8 = G12 at stride 4, 23×28×23",
        "components": "F = G0m - G4, M = G4 - G8, B = G8 (telescoping, not orthogonal)",
        "atlas": "atlas.npy rows are C-order flat indices; use shared/atlas_indexing.atlas_rows(atlas, 'F') for Fortran-flattened images",
        "classifier": "L2 logistic (lbfgs); voxel: PCA k=64, C=10 fixed; A4: see benchmark protocol (decision required)",
        "cohorts": {"development_449_sha256": roster_sha(s449), "reserve_121_sha256": roster_sha(reserve), "isc_108_sha256": roster_sha(isc)},
        "authoritative_sources": {k: SRC[k][3] for k in ["S2B_INTEGRATION", "S5B_NI", "COR_MANIFEST", "S6_RESULTS"]},
        "methodological_evolution": [
            "Stages 1-4 used the 60-person historical cohort with N1/N3b/N4a normalization diagnostics; production PSC-SD maps were retained (normalization outcome C).",
            "Stage 2B moved reliability to the 389 confirmation cohort using frozen Stage 5B supports; resume 9874000 fixed tie handling and G0 vs G0m bookkeeping.",
            "Stage 5A/5B atlas-dependent results were corrected by job 9894342 (C-order atlas); Stage 5B noninferiority and G12/D8 selection were unaffected.",
            "Stage 7A integrated results only; the benchmark protocol is proposed, not executed."],
    }
    write_text(DEST7, "benchmark_protocol_proposed.json", json.dumps(protocol, indent=2, default=str, ensure_ascii=False) + "\n")
    write_text(DEST7, "methodology_freeze_proposed.json", json.dumps(freeze, indent=2, default=str, ensure_ascii=False) + "\n")
    bp = [f"# {PROPOSED}", "", "## Locked benchmark protocol (Stage 7B) — proposal", "",
          "This document is a proposal. It has no authority until the user approves it explicitly. No reserve recordings, images, features or outcomes were accessed to write it; reserve information was limited to participant-ID lists.", "",
          "### 1. Cohorts",
          f"- Primary: benchmark reserve, n = {len(reserve)} (ids sha256 {roster_sha(reserve)[:12]}…). Overlap with development 449 = {len(reserve & s449)}; with the 488-ID development list = {len(reserve & dev488)}.",
          f"- Sensitivity: ISC-admitted reserve, n = {len(isc)}, nested in the 121 = {isc <= reserve}.",
          f"- Independence status: {reserve_status}",
          f"- Eligibility: {protocol['cohorts']['eligibility']}.", "",
          "### 2. Representations",
          "- Primary: G0m (matched-support reference), G12 (mechanically selected Gaussian), D8 (compact, 23×28×23).",
          "- References (descriptive): G0, G4, G8 (= B), corrected A4.",
          "- F and M are not included: they are complementary diagnostics with no development evidence that would justify an independent-cohort claim.", "",
          "### 3. Training (development 449 only)",
          f"- Voxel representations: {protocol['training']['voxel_representations']}.",
          f"- A4: proposed {protocol['training']['A4']['proposed']}. Alternative: {protocol['training']['A4']['alternative_requiring_decision']}. **Decision required.**",
          "- No reserve-based tuning, normalization statistics or support definition.", "",
          "### 4. Endpoint and statistics",
          f"- Primary endpoint: {protocol['endpoint']['primary']}.",
          "- Family (3 comparisons): D8 vs G0m, G12 vs G0m, D8 vs G12; one-sided noninferiority, margin 0.03; Bonferroni α = 0.05/3.",
          "- 20,000 site-stratified paired participant bootstrap replicates; seed 20266208; linear quantiles; ties 0.5; no imputation.",
          "- Decision: noninferior if the adjusted one-sided lower bound > −0.03; otherwise inconclusive. Superiority is not tested. Noninferiority is not equivalence.", "",
          "### 5. Precision (hypothetical scenarios only)",
          f"Normal approximation; one-sided z = {z}. The development-derived discordant-pair fraction (D8 vs G0m, 449 out-of-fold) is {p_disc:.3f}, used only as one scenario input.", "",
          md_table(scen[(scen.n == 121)].drop(columns=["basis"]), 4), "",
          md_table(scen[(scen.n == 108)].drop(columns=["basis"]), 4), "",
          "### 6. Prohibitions", *[f"- {p}" for p in protocol["prohibited"]], ""]
    write_text(DEST7, "benchmark_protocol_proposed.md", "\n".join(bp) + "\n")
    for nm in ["benchmark_protocol_proposed.md", "benchmark_protocol_proposed.json", "methodology_freeze_proposed.json"]:
        check(f"{nm} marked '{PROPOSED}'", PROPOSED in (DEST7 / nm).read_text(), "")

    # ---------------- 17. write tables ----------------
    log("writing tables")
    outs7 = {"authoritative_source_registry.tsv": registry, "cohort_accounting.tsv": cohort_df, "representation_registry.tsv": repreg,
             "integrated_representation_summary.tsv": isumm, "integrated_endpoint_long_format.tsv": lfmt,
             "reliability_fidelity_tradeoffs.tsv": tr, "condition_information_summary.tsv": cond, "spatial_compactness_summary.tsv": compact,
             "cross_site_generalization_summary.tsv": xsite, "individual_difference_summary.tsv": indiv, "clinical_utility_summary.tsv": clin_t,
             "representation_decision_matrix.tsv": dmat, "scientific_claims_registry.tsv": claims_df, "limitations_registry.tsv": lims_df,
             "statistical_family_registry.tsv": fams, "historical_confirmation_comparison.tsv": hc,
             "anchor_verification.tsv": anc, "independent_recalculation.tsv": recalc, "noninferiority_recheck.tsv": nich,
             "superseded_values_correction_table.tsv": chist.assign(label="SUPERSEDED VALUES — correction table only (job 9894342)"),
             "benchmark_precision_scenarios.tsv": scen, "figure_source_data.tsv.gz": figsrc}
    for k, v in outs7.items():
        write_tsv(v, DEST7, k)
    outs4 = {"spatial_scale_summary.tsv": sscale, "spatial_component_summary.tsv": scomp, "spatial_fidelity_summary.tsv": sfid,
             "boundary_normalization_summary.tsv": bnorm, "filtering_sampling_summary.tsv": fsamp,
             "source_registry.tsv": registry[registry.source_id.isin(STAGE4_IDS)]}
    for k, v in outs4.items():
        write_tsv(v, DEST4, k)
    # superseded-value scan: no current table (other than the correction table) may contain an "original" atlas value column
    bad = [k for k, v in {**outs7, **outs4}.items() if k != "superseded_values_correction_table.tsv" and isinstance(v, pd.DataFrame)
           and any(re.search(r"_original_|regional_mean_pearson_median$|A5A_", str(c)) for c in v.columns)]
    bad += [k for k, v in outs7.items() if k not in ("superseded_values_correction_table.tsv", "authoritative_source_registry.tsv")
            and isinstance(v, pd.DataFrame) and v.astype(str).apply(lambda s: s.str.startswith("A5A_")).any().any()]
    check("no superseded anatomical value columns/rows in current tables or figures", not bad, bad)
    check("integrated summary covers the 8 Stage 2B representations", list(isumm.representation) == REPS8, "")
    check("long-format: unavailable endpoints marked 'not evaluated' (never imputed)",
          lfmt[lfmt.value.isna()].availability.eq("not evaluated").all(), f"{int(lfmt.value.isna().sum())} not-evaluated rows")
    allowed_roots = [str(A), str(SPLIT), str(ISC_PLAN), str(Path(__file__).resolve())]
    check("all files read are authoritative result/config files or ID metadata (no reserve/raw images opened)",
          all(any(p.startswith(r) for r in allowed_roots) for p in READ_LOG) and not any(p.endswith(".nii.gz") for p in READ_LOG),
          f"{len(set(READ_LOG))} files read; emotion maps tested for existence only")
    check("source directories unmodified (no outputs written inside source result directories)",
          all(not str(DEST7).startswith(str(A / d)) and not str(DEST4).startswith(str(A / d)) for d in (S2B, S5B, COR, S5A, H4, S3D, S3N)), "")

    # ---------------- 18. manuscript outline ----------------
    def nv(rep, col, d=3):
        return fmt(I.loc[rep, col], d)
    ms = [f"# Beyond Reliability: Multiscale Information Preservation in Functional Brain Images", "",
          "Manuscript evidence outline (working draft generated from verified Stage 7A tables; no citations are supplied here — references must be added by the authors).", "",
          "## Central question",
          "To what extent do spatial processing and dimensionality reduction improve reliability and functional-condition informativeness in compact 3D brain variability images, and what original spatial and individual-specific variation is attenuated?", "",
          "## Contribution", "A trade-off characterization across six separately reported dimensions; no composite score and no universally optimal representation.", "",
          "## Results skeleton (each statement → table / figure)",
          f"1. Reliability: G12 within-participant signed agreement {nv('G12','within_signed_agreement')} vs G0m {nv('G0m','within_signed_agreement')}; across-person {nv('G12','across_voxel_signed_agreement')} vs {nv('G0m','across_voxel_signed_agreement')} → integrated_representation_summary.tsv, Fig. 3.",
          f"2. Attenuation: G12 retains {nv('G12','between_person_variance_retention')} of between-person variance; disagreement variance ratio {nv('G12','error_variance_ratio_median',4)} (median; ≈{1/I.loc['G12','error_variance_ratio_median']:.0f}-fold) and {nv('G12','error_variance_ratio_total',4)} (total; ≈{1/I.loc['G12','error_variance_ratio_total']:.0f}-fold) → reliability_fidelity_tradeoffs.tsv.",
          f"3. Condition information: G12/D8 noninferior to G0m (adjusted lower bounds {nisel.loc['G12','adjusted_one_sided_lower']:+.4f}/{nisel.loc['D8','adjusted_one_sided_lower']:+.4f}; margin −0.03) → Fig. 5.",
          f"4. Compactness: D8 23×28×23 = 14,812 voxels, 60.94× full-grid reduction; {cmp_.loc['D8','valid_compression_vs_shared_mask_median']:.1f}× valid-sample reduction → Fig. 4.",
          f"5. Corrected anatomical hierarchy: A4 {a4c:.3f}, A5 {cvals['A5']:.3f}, A8 {cvals['A8']:.3f}; C3 inconclusive → Fig. 6.",
          "6. Cross-site: A4 transfers in both directions; Stage 5B asymmetric; descriptive only → Fig. 7.",
          "7. Individual differences: identification at ceiling; variance retention falls with scale → Fig. 8.",
          "8. Fidelity and components: F + M + B = G0m exactly; components non-orthogonal → Fig. 9.",
          "9. Clinical: nine retained models reported; not a controlled scale comparison → clinical_utility_summary.tsv.", "",
          "## Wording constraints", "- No 'first' claims; no claim that removed variation is noise or neural; split-half is not test–retest; noninferiority is not equivalence.", "",
          "## Discussion points", "- Reliability is not sufficient: gains coincide with ~4-fold between-person variance loss.",
          "- Compact D8 preserves Rest–Movie ordering in development data; independent confirmation requires the proposed benchmark.", ""]
    write_text(DEST7, "manuscript_evidence_outline.md", "\n".join(ms) + "\n")

    # ---------------- 19. reports ----------------
    log("reports")
    rep4 = [f"# Stage 4 — Spatial-information consolidation (spatial_information_consolidation_v01, job {JOB})", "",
            "Result-level consolidation of existing evidence (no new image processing). Generated by the Stage 7A executable "
            "(`stage_7_integrated_evaluation/scripts/integrated_evaluation.py`) under the same Slurm job. Historical-60 and confirmation-389 results are kept separate.", "",
            "## 7.1 Scale behaviour",
            "Historical 60 (N1 shared full-recording denominator, distributed subsets):", "",
            md_table(n1[["fwhm", "spearman", "across_participant_voxel_spearman", "amplitude_retention", "fidelity_opposite_pearson"]], 3), "",
            "Confirmation 389 (production PSC-SD, Stage 2B):", "",
            md_table(isumm[["representation", "within_signed_agreement", "across_voxel_signed_agreement", "signed_rms_retention", "between_person_variance_retention", "opposite_subset_fidelity", "paired_accuracy_matched389"]], 3), "",
            "The two cohorts differ in normalization and subset policy; agreement in direction (reliability rises, amplitude and opposite-subset fidelity fall with FWHM) is descriptive.", "",
            "## 7.2 Components F = G0m − G4, M = G4 − G8, B = G8",
            f"Reconstruction identity F + M + B = G0m holds to {float(decomp.decomposition_max_abs_float64.max()):.1e} (float64). The components are not orthogonal; RMS ratios are relative amplitudes, not additive fractions of variance.", "",
            md_table(scomp[scomp.component.isin(["F", "M", "B (= G8)"])].pivot(index="quantity", columns="component", values="value").reset_index(), 3), "",
            "## 7.3 Boundary, low-baseline, normalization and extreme values", "",
            md_table(strata[["representation", "stratum", "median_spearman", "median_voxels", "median_disagreement_ms"]] if len(strata) else pd.DataFrame(), 4), "",
            md_table(bnorm[bnorm.cohort == "60"][["analysis", "representation", "value", "detail"]], 3), "",
            "G0m vs G0 (family A): " + "; ".join(f"{r.endpoint} {r.difference:+.4f} ({r.classification})" for r in rc[rc.family == 'A_support_restriction'].itertuples()) + ".",
            "Shared normalization (N2) gains reflect shared preprocessing; boundary-associated information is not necessarily neural.", "",
            "## 7.4 Fidelity (corrected regional + unaffected nonregional)",
            "Comparison types are kept separate (native_common_support / direct_sampled_coordinates / reconstructed_native_grid). Fidelity to G0m is not biological ground truth.", "",
            md_table(sfid[sfid.source_id.isin(["S5B_FIDELITY", "COR_REGFID"])].pivot_table(index=["representation", "comparison"], columns=["measure", "target"], values="value").reset_index().round(3).rename(columns=str), 3), "",
            "## 7.5 Filtering vs sampling", "",
            md_table(fsamp[fsamp.source_id == "S5B_FS"][["downsampled", "matched_gaussian", "difference", "adjusted_one_sided_lower", "classification", "full_grid_reduction"]], 4), "",
            "D_s equals G_FWHM exactly at sampled coordinates, so agreement there is not independent evidence; D6 vs G9 is not established (not shown inferior).", "",
            "## Verification", f"See verification.tsv (shared with Stage 7A job {JOB}).", ""]
    write_text(DEST4, "report.md", "\n".join(rep4) + "\n")

    r7 = [f"# Stage 7A — Integrated development-cohort evaluation and methodological freeze (job {JOB})", "",
          "Result-level integration only: no benchmark execution, no reserve access, no refitting, no new representations. Six dimensions are reported separately; no composite score is formed.", "",
          "## 1. Cohorts", md_table(cohort_df[["cohort", "n", "RU", "CBIC", "status"]], 0), "",
          "The matched-389 discrimination metrics are out-of-fold development predictions.", "",
          "## 2. Integrated comparison (matched 389 unless stated)",
          md_table(isumm[["representation", "paired_accuracy_matched389", "paired_accuracy_449", "within_signed_agreement", "across_voxel_signed_agreement",
                          "signed_rms_retention", "between_person_variance_retention", "normalized_disagreement", "opposite_subset_fidelity", "identification_accuracy"]], 3), "",
          "## 3. Reliability",
          f"G12 and D8 show much higher signed agreement than G0m (within {nv('G12','within_signed_agreement')}/{nv('D8','within_signed_agreement')} vs {nv('G0m','within_signed_agreement')}; across {nv('G12','across_voxel_signed_agreement')}/{nv('D8','across_voxel_signed_agreement')} vs {nv('G0m','across_voxel_signed_agreement')}), but only about a quarter of between-person variance remains ({nv('G12','between_person_variance_retention')}/{nv('D8','between_person_variance_retention')}).",
          f"Disagreement variance falls ≈{1/I.loc['G12','error_variance_ratio_median']:.0f}-fold (median per-coordinate ratio; ≈{1/I.loc['G12','error_variance_ratio_total']:.0f}-fold on total variances) while between-person variance falls ≈{1/I.loc['G12','between_person_variance_retention']:.1f}-fold (derived descriptive quantities).",
          "These data do not show that the gains are all artificial, that the removed variation is all noise, or that it is all neural. Within-session split-half agreement is not test–retest reliability.", "",
          "## 4. Condition information (corrected)",
          md_table(cond[cond.table == "corrected Stage 5A configuration"][["item", "label", "paired_accuracy", "ci95_low", "ci95_high", "auroc", "balanced_accuracy"]], 3), "",
          md_table(cond[cond.table == "corrected Stage 5A primary contrast"][["item", "label", "paired_accuracy", "adj_ci_low", "adj_ci_high", "status"]], 3), "",
          f"A4 permutation test: observed {cperm.observed.iloc[0]:.3f}; null mean {cperm.null_mean.iloc[0]:.3f}, 95th percentile {cperm.null_q95.iloc[0]:.3f}, max {cperm.null_max.iloc[0]:.3f}; p = {cperm.p_value.iloc[0]:.4f} ({int(cperm.n_permutations.iloc[0])} permutations).",
          "C3 (A5 − A4) is inconclusive: neither superiority nor equivalence. Shuffle strata are the 63 atlas regions (lower index wins on overlap) plus one large outside-atlas stratum (≈59% of union voxels); shuffling therefore does not remove only fine-scale neural information.", "",
          "## 5. Noninferiority (primary design unchanged: margin 0.03, 9 comparisons, one-sided Bonferroni, 20,000 bootstrap)",
          md_table(ni[["contrast_id", "processed", "processed_paired_accuracy", "difference", "adjusted_one_sided_lower", "noninferiority"]], 4), "",
          f"All 9 primary comparisons pass; all {int((g0ni.noninferiority.astype(str).str.upper().str.contains('PASS')).sum())} secondary comparisons vs G0 pass (secondary only). G12 is the mechanically selected Gaussian, D8 the coarsest passing downsampled representation and B (= G8) the strongest component. D6 vs G9 is not established. Noninferiority is not equivalence.",
          f"Independent bootstrap re-check (different random stream, {N_BOOT_CHECK} replicates): {int(agree.sum())}/{len(nich)} classifications agree.", "",
          "## 6. Compactness",
          "Full-grid reduction, valid-support reduction and classifier dimensionality are distinct quantities.",
          md_table(compact[["representation", "grid_shape", "full_grid_voxels", "full_grid_reduction", "valid_samples_median", "valid_reduction_vs_shared_mask", "classifier_dimensionality"]], 2), "",
          "D8: 91×109×91 = 902,629 → 23×28×23 = 14,812 voxels (60.94×). Spatial-sample reduction is not NIfTI file size; PCA 64 components and A4's up to 126 features are separate quantities.", "",
          "## 7. Cross-site (descriptive)",
          md_table(xsite[xsite.representation.isin(["G0m", "G12", "D8", "A4 (corrected 5A)", "A8 (corrected 5A)"])][["representation", "scheme", "paired_accuracy", "difference_vs_G0m", "balanced_accuracy_fixed_threshold", "auroc", "flags"]], 3), "",
          "A4 transfers well in both directions. Stage 5B transfer is asymmetric; G12/D8 narrowly satisfy the descriptive criterion. Fixed-threshold portability is limited. No formal cross-site noninferiority claim is made.", "",
          "## 8. Individual differences",
          "Identification is at ceiling for all representations and is not evidence of clinically relevant traits; stable participant patterns may be non-neural.", "",
          "## 9. Clinical utility",
          md_table(clin_t[["model_id", "target", "representation", "cohort", "n", "r2", "mse", "mae", "demographic_adjustment"]], 4), "",
          "Not a controlled scale comparison. Strong condition information does not establish clinical utility. Models were not refit; outcomes and predictions were not read.", "",
          "## 10. Decision matrix", md_table(dmat[["use_case", "representation", "recommended_role", "principal_caveat"]]), "",
          "## 11. Claims registry", md_table(claims_df[["claim_id", "claim", "classification"]]), "",
          "## 12. Anchors", md_table(anc, 4), "",
          "## 13. Correction table (superseded values; not used elsewhere)", md_table(chist[["configuration", "metric", "original", "corrected", "conclusion_changes"]], 3), "",
          "## 14. Proposed benchmark and freeze", f"See benchmark_protocol_proposed.md/.json and methodology_freeze_proposed.json — {PROPOSED}.", "",
          "## 15. Limitations", *[f"- {r.limitation}" for r in lims_df.itertuples()], "",
          "## 16. Verification"]
    vdf = pd.DataFrame(verif)
    r7 += [f"{(vdf.status == 'PASS').sum()}/{len(vdf)} checks PASS; FAIL = {(vdf.status == 'FAIL').sum()}."]
    r7 += [f"- FAIL {r.check}: {r.detail}" for r in vdf[vdf.status == "FAIL"].itertuples()]
    write_text(DEST7, "report.md", "\n".join(r7) + "\n")

    # ---------------- 20. config, verification, completion ----------------
    expected7 = ["report.md", "config.json", "authoritative_source_registry.tsv", "cohort_accounting.tsv", "representation_registry.tsv",
                 "integrated_representation_summary.tsv", "integrated_endpoint_long_format.tsv", "reliability_fidelity_tradeoffs.tsv",
                 "condition_information_summary.tsv", "spatial_compactness_summary.tsv", "cross_site_generalization_summary.tsv",
                 "individual_difference_summary.tsv", "clinical_utility_summary.tsv", "representation_decision_matrix.tsv",
                 "scientific_claims_registry.tsv", "limitations_registry.tsv", "statistical_family_registry.tsv",
                 "historical_confirmation_comparison.tsv", "benchmark_protocol_proposed.md", "benchmark_protocol_proposed.json",
                 "methodology_freeze_proposed.json", "manuscript_evidence_outline.md", "figure_source_data.tsv.gz"]
    cfg = dict(job=JOB, smoke=SMOKE, implementation=str(Path(__file__).resolve()), implementation_sha256=impl_sha,
               python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__,
               n_boot_check=N_BOOT_CHECK, seed_check=SEED_CHECK, margin=MARGIN, dest7=str(DEST7), dest4=str(DEST4),
               scope="result-level integration; no reserve access; no refitting; no representation generation")
    write_text(DEST7, "config.json", json.dumps(cfg, indent=2) + "\n")
    missing = [f for f in expected7 if not (DEST7 / f).exists()]
    check("all required Stage 7A outputs present", not missing, missing)
    big = [str(p) for p in list(DEST7.rglob("*")) + list(DEST4.rglob("*")) if p.is_file() and p.stat().st_size > 20e6]
    check("no large files duplicated (all outputs < 20 MB)", not big, big)
    vdf = pd.DataFrame(verif)
    write_tsv(vdf, DEST7, "verification.tsv")
    write_tsv(vdf, DEST4, "verification.tsv")
    ok = (vdf.status == "FAIL").sum() == 0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    comp7 = dict(status="COMPLETE" if ok else "COMPLETE_WITH_FAILURES", job=JOB, smoke=SMOKE, checks=len(vdf), passed=int((vdf.status == "PASS").sum()),
                 failed=int((vdf.status == "FAIL").sum()), runtime_s=round(time.time() - T0, 1), peak_rss_mb=round(peak, 1),
                 implementation_sha256=impl_sha, report_sha256=sha256(DEST7 / "report.md"),
                 outputs={p.name: sha256(p) for p in sorted(DEST7.iterdir()) if p.is_file() and p.name not in ("completion.json", "log.txt")})
    write_text(DEST7, "completion.json", json.dumps(comp7, indent=2) + "\n")
    comp4 = dict(status=comp7["status"], job=JOB, smoke=SMOKE, generated_by=str(Path(__file__).resolve()), implementation_sha256=impl_sha,
                 report_sha256=sha256(DEST4 / "report.md"), stage7a_result=str(DEST7),
                 outputs={p.name: sha256(p) for p in sorted(DEST4.iterdir()) if p.is_file() and p.name != "completion.json"})
    write_text(DEST4, "completion.json", json.dumps(comp4, indent=2) + "\n")
    log(f"done: {comp7['passed']}/{comp7['checks']} PASS, {comp7['failed']} FAIL; peak RSS {peak:.0f} MB")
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
#   # source-validation smoke run (2,000 re-check bootstrap replicates; separate *_smoke directories)
#   sbatch --export=ALL,EXPERIMENT_NAME=integrated_development_evaluation_v01,SMOKE=1 --time=00:30:00 \
#          slurms/integrated_evaluation.slurm
#   # full Stage 7A + Stage 4 consolidation (2 CPUs, 12 GB, 1 h)
#   sbatch --export=ALL,EXPERIMENT_NAME=integrated_development_evaluation_v01 slurms/integrated_evaluation.slurm
