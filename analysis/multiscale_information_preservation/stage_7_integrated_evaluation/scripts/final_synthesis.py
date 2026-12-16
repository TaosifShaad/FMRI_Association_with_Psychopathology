#!/usr/bin/env python3
"""Stage 7B - Final scientific synthesis and research completion (result-level integration and documentation only).

What this program does
  * Verifies every authoritative source (the 66 Stage 7A registry entries, the Stage 7A and Stage 4 consolidation
    outputs, the benchmark independence audit 10184263 and the locked benchmark 10188138) against recorded SHA-256
    checksums before any synthesis. A checksum mismatch stops the run.
  * Builds the final cohort accounting, representation summary, benchmark summary, claims registry (superseding the
    interpretation-level Stage 7A registry), limitations registry, representation decision matrix, methodological
    deviations, reproducibility manifest, manuscript tables, manuscript evidence package and figure inventory.
  * Copies the verified publication figures (small PNG/PDF files only) and regenerates two schematics whose Stage 7A
    text became stale (methodology, representation hierarchy) plus one supplementary chart of retained clinical-model
    metrics, all from verified source tables.
  * Re-verifies at the end that no locked benchmark or historical output changed.

What this program never does
  * fit, refit or apply any model; generate or read any image; read raw fMRI, reserve images, phenotype/outcome values
    or clinical predictions; run any new confirmatory statistical test; modify any historical output.
"""
import gzip
import hashlib
import json
import os
import platform
import re
import resource
import shutil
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
SOURCE_ANALYSIS = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ROOT", SOURCE_ANALYSIS.parents[1])).resolve()
A = ROOT / "analysis/multiscale_information_preservation"
S7 = A / "stage_7_integrated_evaluation"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import integrated_evaluation as ie  # noqa: E402  (registry + helpers only; its main() is never called)

JOB = os.environ.get("SLURM_JOB_ID", "local")
SMOKE = os.environ.get("SMOKE", "0") not in ("", "0")
EXPERIMENT = "final_scientific_synthesis_v01" + ("_smoke" if SMOKE else "")
DEST = Path(os.environ.get("DEST", S7 / "results" / EXPERIMENT / JOB))
SELF = Path(__file__).resolve()

S7A = "stage_7_integrated_evaluation/results/integrated_development_evaluation_v01/10111715"
S4C = "stage_4_spatial_information/results/spatial_information_consolidation_v01/10111715"
AUD = "stage_7_integrated_evaluation/results/benchmark_independence_audit_v01/10184263"
BEN = "stage_7_integrated_evaluation/results/locked_benchmark_v01/10188138"
S2B, S5B, COR, S5A = ie.S2B, ie.S5B, ie.COR, ie.S5A
S3D, S3N, S2A, S1 = ie.S3D, ie.S3N, ie.S2A, ie.S1

EXPECT = {
    "S7A_REPORT": "8c607ea49d82fe8184803e22135de8c453fec481fb52fdae911a042623b16403",
    "S7A_IMPL": "e40947f3102d881f65e1be8d0788690242ddf5c673a1221e80f524012023bad6",
    "BEN_IMPL": "c88c67986a783d074e4c643f1d24de04533dc4c88f6356b2a18f4d992684e6c7",
    "BEN_REPORT": "127360292d42911313ad159289ed91ac99faf0fc018957912ae8fd49c447ff87",
    "BEN_FREEZE": "1063156bd1f8989f35710929ee80fd2ef5ddb35724e83beae534a1055763c068",
    "BEN_MODELS": "864724973ee6836ff1f64bc80610630502ffbbdc5ced8220fd9feaa1a210de53",
    "BEN_PRED": "acc920a50e77079ee3af3dddc184326f1055088d2f0305f42da65c0acb5af59d",
    "AUDIT_MANIFEST": "e389c4cf8167fab572fb5f30843906bba848f6d21c65d74dd3221f92121354e2",
    "POLICY": "95ac01cbe2204fecf76002f4774118900b0ca5c77d022bca38853ea11ae2bcd7",
    "PROPOSED_FREEZE": "5d2b925a44728cbdcaad6423d98ca77e58ba90bcba34fb493f8d4c1fb773b833",
}
# orientation values supplied in the Stage 7B instruction (rounded); full precision is read from the benchmark
ORIENT = {"D8-G0m": (-0.0083, -0.0661), "G12-G0m": (0.0083, -0.0496), "D8-G12": (-0.0165, -0.0552)}
MARGIN = 0.03
COL = {"original": "#5f5f5f", "gaussian": "#257de0", "down": "#f47230", "anat": "#6a4ce2", "comp": "#1baf7a"}

READS = []          # every file opened for content (verification: no image / reserve / phenotype access)
CHECKS = []         # verification rows
LOGF = None


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
def log(msg):
    line = f"[{time.time() - T0:7.1f}s] {msg}"
    print(line, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(p):
    p = str(p)
    if p.startswith("/"):
        return Path(p)
    if p.startswith("analysis/") or p.startswith("metadata/") or p.startswith("scripts/"):
        return ROOT / p
    return A / p


def rel(p):
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def rtsv(p, **kw):
    p = resolve(p)
    READS.append(str(p))
    return pd.read_csv(p, sep="\t", **kw)


def rjson(p):
    p = resolve(p)
    READS.append(str(p))
    return json.loads(p.read_text())


def rtext(p):
    p = resolve(p)
    READS.append(str(p))
    return p.read_text()


def check(group, name, ok, detail=""):
    CHECKS.append(dict(group=group, check=name, status="PASS" if bool(ok) else "FAIL", detail=str(detail)[:500]))
    log(f"{'PASS' if ok else 'FAIL'} [{group}] {name} {detail if not ok else ''}")
    return bool(ok)


def write_tsv(df, name):
    p = DEST / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, p)
    return p


def write_text(name, text):
    p = DEST / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)
    return p


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.4f}"


def ci3(lo, hi):
    return f"{lo:.3f}–{hi:.3f}"


def md_table(df, digits=3):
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


def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k].astype(str) == str(v)).to_numpy()
    sub = df[m]
    if len(sub) != 1:
        raise ValueError(f"expected one row for {kw}, found {len(sub)}")
    return sub.iloc[0]


# ---------------------------------------------------------------------------------------------------------------
# 1. source verification
# ---------------------------------------------------------------------------------------------------------------
def state_json_reconstructed_sha(p):
    """The locked benchmark writes completion.json (recording state.json) and then sets state['phase_D'] = 'PASS' in the
    same second. Reconstruct the recorded state by removing only that final flag, serialized exactly as ci.atomic_json."""
    st = json.loads(Path(p).read_text())
    if set(st) - {"phase_D"} and st.get("phase_D") == "PASS":
        st.pop("phase_D")
        return hashlib.sha256(json.dumps(st, indent=2, default=str).encode()).hexdigest() + "*"
    return sha(p)


def verify_completion_outputs(reldir, group, rows, stage, job, role, cohort, skip=()):
    comp_p = resolve(reldir) / "completion.json"
    comp = rjson(comp_p)
    outs = comp.get("outputs", {})
    bad = []
    for name, want in outs.items():
        if name in skip:
            continue
        p = resolve(reldir) / name
        got = sha(p) if p.exists() else "MISSING"
        if got != want and group == "BEN" and name == "state.json":
            got = state_json_reconstructed_sha(p)  # see DV14: only the final phase_D flag was added after completion.json
        if got.rstrip("*") != want:
            bad.append(name)
        rows.append(dict(source_id=f"{group}:{name}", stage=stage, experiment=Path(reldir).parts[-2], job=job,
                         path=rel(p), sha256_recorded=want, sha256_verified=got, match=got.rstrip("*") == want,
                         completion=comp.get("status", "?"), role=role, supersession="authoritative", cohort=cohort))
    rows.append(dict(source_id=f"{group}:completion.json", stage=stage, experiment=Path(reldir).parts[-2], job=job,
                     path=rel(comp_p), sha256_recorded="(this run)", sha256_verified=sha(comp_p), match=True,
                     completion=comp.get("status", "?"), role="completion record", supersession="authoritative",
                     cohort=cohort))
    return comp, bad


def sources():
    rows = []
    reg_p = resolve(S7A) / "authoritative_source_registry.tsv"
    reg = rtsv(reg_p)
    check("sources", "Stage 7A source registry lists exactly the 66 Stage 7A sources (ids equal integrated_evaluation.SRC)",
          set(reg.source_id) == set(ie.SRC) and len(reg) == 66, f"{len(reg)} rows")
    mism = []
    for r in reg.itertuples(index=False):
        p = resolve(r.path)
        got = sha(p) if p.exists() else "MISSING"
        ok = got == r.sha256
        if not ok:
            mism.append(r.source_id)
        rows.append(dict(source_id=r.source_id, stage=r.stage, experiment=r.experiment, job=r.job, path=rel(p),
                         sha256_recorded=r.sha256, sha256_verified=got, match=ok, completion=r.completion,
                         role=r.role, supersession=r.supersession, cohort=r.cohort))
    check("sources", "all 66 Stage 7A registry sources match their recorded SHA-256", not mism, ",".join(mism))

    comp7a, bad = verify_completion_outputs(S7A, "S7A", rows, "7A", "10111715", "Stage 7A integrated output",
                                            "development 449 / 389 / 60")
    check("sources", "Stage 7A outputs unchanged (completion.json checksums)", not bad and comp7a["status"] == "COMPLETE", bad)
    check("sources", "Stage 7A report SHA-256 equals the recorded value",
          sha(resolve(S7A) / "report.md") == EXPECT["S7A_REPORT"])
    comp4, bad = verify_completion_outputs(S4C, "S4C", rows, "4", "10111715", "final Stage 4 consolidation",
                                           "historical 60; confirmation 389")
    check("sources", "Stage 4 final consolidation outputs unchanged", not bad, bad)

    man = rjson(resolve(AUD) / "audit_manifest.json")
    msha = sha(resolve(AUD) / "audit_manifest.json")
    check("sources", "independence audit manifest SHA-256 (10184263)", msha == EXPECT["AUDIT_MANIFEST"], msha)
    bad = []
    for grp in ("scripts", "outputs"):
        for name, want in man.get(grp, {}).items():
            p = (S7 / "scripts" / name) if grp == "scripts" else (resolve(AUD) / name)
            want_sha = want if isinstance(want, str) else want.get("sha256", "")
            got = sha(p) if p.exists() else "MISSING"
            if got != want_sha:
                bad.append(name)
            rows.append(dict(source_id=f"AUD:{name}", stage="7 audit", experiment="benchmark_independence_audit_v01",
                             job="10184263", path=rel(p), sha256_recorded=want_sha, sha256_verified=got,
                             match=got == want_sha, completion=man.get("status", "")[:40], role=f"audit {grp[:-1]}",
                             supersession="authoritative (accepted by user)", cohort="reserve 121 (ids only)"))
    rows.append(dict(source_id="AUD:audit_manifest.json", stage="7 audit", experiment="benchmark_independence_audit_v01",
                     job="10184263", path=rel(resolve(AUD) / "audit_manifest.json"), sha256_recorded=EXPECT["AUDIT_MANIFEST"],
                     sha256_verified=msha, match=msha == EXPECT["AUDIT_MANIFEST"], completion="accepted",
                     role="audit manifest", supersession="authoritative", cohort="reserve 121 (ids only)"))
    check("sources", "independence audit scripts and outputs match the audit manifest", not bad, bad)

    compb, bad = verify_completion_outputs(BEN, "BEN", rows, "7 locked benchmark", "10188138",
                                           "locked benchmark output (unmodified)", "train 449; benchmark 121 (108, 107 descriptive)")
    check("sources", "locked benchmark outputs unchanged (all completion.json checksums)",
          not bad and compb["status"] == "COMPLETE" and compb["passed"] == compb["checks"] == 64, bad)
    for k, f in [("BEN_REPORT", "report.md"), ("BEN_FREEZE", "approved_methodology_freeze.json"),
                 ("BEN_MODELS", "final_models.npz"), ("BEN_PRED", "benchmark_predictions.tsv.gz")]:
        check("sources", f"locked benchmark {f} SHA-256 equals the reported value", sha(resolve(BEN) / f) == EXPECT[k])
    check("sources", "locked benchmark implementation SHA-256 unchanged",
          sha(SOURCE_ANALYSIS / "stage_5_condition_information/scripts/locked_benchmark.py") == EXPECT["BEN_IMPL"] == compb["implementation_sha256"])
    check("sources", "Stage 7A implementation SHA-256 unchanged (imported for registry/helpers only)",
          sha(S7 / "scripts/integrated_evaluation.py") == EXPECT["S7A_IMPL"])
    check("sources", "Stage 7A proposed freeze preserved unchanged",
          sha(resolve(S7A) / "methodology_freeze_proposed.json") == EXPECT["PROPOSED_FREEZE"])
    for f in sorted((resolve(BEN) / "figures").glob("*")):
        rows.append(dict(source_id=f"BENFIG:{f.name}", stage="7 locked benchmark", experiment="locked_benchmark_v01",
                         job="10188138", path=rel(f), sha256_recorded="(not in completion.json)", sha256_verified=sha(f),
                         match=True, completion="COMPLETE", role="benchmark figure", supersession="authoritative",
                         cohort="benchmark 121"))
    pc = rjson(resolve(BEN) / "phase_checksums.json")
    seqs = [pc[k]["sequence"] for k in ("A_freeze", "B_models", "C_predictions_before_scoring", "D_evaluation")]
    check("sources", "benchmark phase order freeze < models < predictions < scoring", seqs == [1, 2, 3, 4], seqs)

    extra = [
        ("POLICY", "production", "-", ROOT / "metadata/preprocessing_motion_policy_v02.json",
         "frozen production temporal/motion/nuisance/mask policy (verified by stage_2.py FROZEN hash)", EXPECT["POLICY"]),
        ("PROD_STAGE2", "production", "-", ROOT / "scripts/preprocessing/stage_2/scripts/stage_2.py",
         "production PSC-SD implementation (constants read for documentation; not executed)", None),
        ("S1_REPORT", "1", "9335499", A / S1 / "report.md", "Stage 1 representation audit report", None),
        ("S2A_DECISION_JSON", "2A", "9335499", A / S2A / "feasibility_decision.json", "Stage 2A decision (also in 7A registry)", None),
        ("CLEANUP_RECEIPT", "storage", "-", ROOT / "metadata/storage_cleanup/cleanup_receipt_20261211.json",
         "deleted caches and regeneration instructions", None),
        ("ATLAS_NPY", "atlas", "7793951", ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/atlas.npy",
         "frozen Harvard-Oxford atlas array (C-order rows)", None),
        ("ATLAS_INDEXING", "shared", "-", A / "shared/atlas_indexing.py", "shared atlas-indexing module (C-order)", None),
        ("PROVENANCE", "project", "-", A / "provenance_manifest.json", "permanent provenance (living document; read at start)", None),
    ]
    for sid, stage, job, p, role, want in extra:
        got = sha(p)
        ok = (want is None) or got == want
        rows.append(dict(source_id=sid, stage=stage, experiment="-", job=job, path=rel(p),
                         sha256_recorded=want or "(recorded here)", sha256_verified=got, match=ok, completion="-",
                         role=role, supersession="authoritative", cohort="-"))
        if want:
            check("sources", f"{sid} SHA-256 equals frozen value", ok, got)
    prod_src = rtext(ROOT / "scripts/preprocessing/stage_2/scripts/stage_2.py")
    check("sources", "production stage_2.py pins the frozen policy hash", EXPECT["POLICY"] in prod_src)
    reg_df = pd.DataFrame(rows)
    return reg_df, comp7a, compb


# ---------------------------------------------------------------------------------------------------------------
# 2. load authoritative values
# ---------------------------------------------------------------------------------------------------------------
def load():
    V = {}
    T = {}
    s7 = lambda n: rtsv(f"{S7A}/{n}")  # noqa: E731
    bn = lambda n: rtsv(f"{BEN}/{n}")  # noqa: E731
    for n in ["integrated_representation_summary", "reliability_fidelity_tradeoffs", "condition_information_summary",
              "cross_site_generalization_summary", "individual_difference_summary", "clinical_utility_summary",
              "spatial_compactness_summary", "historical_confirmation_comparison", "cohort_accounting",
              "representation_registry", "statistical_family_registry", "limitations_registry",
              "scientific_claims_registry", "noninferiority_recheck", "anchor_verification", "representation_decision_matrix"]:
        T["7a_" + n] = s7(n + ".tsv")
    for n in ["benchmark_performance_summary", "primary_noninferiority", "paired_discordance_summary",
              "secondary_comparisons", "nested108_sensitivity", "nested107_sensitivity", "sensitivity_cohort_comparison",
              "site_specific_metrics", "threshold_diagnostics", "spatial_compactness_summary",
              "development_benchmark_comparison", "benchmark_eligibility", "sensitivity_cohort_membership",
              "benchmark_claims_registry", "final_training_verification", "verification"]:
        T["b_" + n] = bn(n + ".tsv")
    T["s5b_ni"] = rtsv(f"{S5B}/primary_noninferiority.tsv")
    T["s5b_fs"] = rtsv(f"{S5B}/filtering_vs_sampling_contrasts.tsv")
    T["s2b_matched"] = rtsv(f"{S2B}/matched_cohort_condition_performance.tsv")
    T["s2b_contrasts"] = rtsv(f"{S2B}/primary_reliability_contrasts.tsv")
    T["s2b_g0ni"] = rtsv(f"{S2B}/full_mask_noninferiority_sensitivity.tsv")
    T["cor_perf"] = rtsv(f"{COR}/corrected_performance_summary.tsv")
    T["cor_contrasts"] = rtsv(f"{COR}/corrected_primary_contrasts.tsv")
    T["cor_perm"] = rtsv(f"{COR}/corrected_permutation_null.tsv")
    T["cor_hist"] = rtsv(f"{COR}/historical_vs_corrected_metrics.tsv")
    T["s4c_fid"] = rtsv(f"{S4C}/spatial_fidelity_summary.tsv")
    V["freeze"] = rjson(f"{BEN}/approved_methodology_freeze.json")
    V["registry"] = rjson(f"{BEN}/final_model_registry.json")
    V["exposure"] = rjson(f"{AUD}/exposure_summary.json")
    V["s2a"] = rjson(f"{S2A}/feasibility_decision.json")
    V["s3d"] = rjson(f"{S3D}/diagnostic_decision.json")
    V["s3n"] = rjson(f"{S3N}/normalization_decision.json")
    V["policy"] = rjson(ROOT / "metadata/preprocessing_motion_policy_v02.json")
    V["cleanup"] = rjson(ROOT / "metadata/storage_cleanup/cleanup_receipt_20261211.json")
    V["cohorts_cfg"] = rjson(A / "config/cohorts.json")
    V["s1_report"] = rtext(f"{S1}/report.md")

    irs = T["7a_integrated_representation_summary"].set_index("representation")
    rft = T["7a_reliability_fidelity_tradeoffs"].set_index("representation")
    V["irs"], V["rft"] = irs, rft
    perf = T["b_benchmark_performance_summary"].set_index("representation")
    V["bperf"] = perf
    ni = T["b_primary_noninferiority"].set_index("contrast")
    V["bni"] = ni
    V["dev_ni"] = T["s5b_ni"].set_index("processed")
    V["fs"] = T["s5b_fs"].set_index("downsampled")
    cp = T["cor_perf"].set_index("config")
    V["cor"] = cp
    cc = T["cor_contrasts"]
    V["C3"] = one(cc, contrast="C3", endpoint="paired_ordering_accuracy")
    cis = T["7a_condition_information_summary"]
    pa = cis[cis.label.astype(str) == "paired_ordering_accuracy"]
    V["cstatus"] = {str(r.item).split(" ")[0]: str(r.status) for r in pa.itertuples(index=False) if str(r.item).startswith("C")}
    V["perm_p"] = float(one(T["cor_perm"], statistic="paired_ordering_accuracy", version="corrected").p_value)
    m = T["b_sensitivity_cohort_membership"]
    V["membership"] = dict(
        n121=int(m.primary_121.sum()), n108=int(m.isc_108.sum()), n107=int(m.strict_107.sum()),
        n107_108=int((m.strict_107 & m.isc_108).sum()), n_exposed=int(m.pilot_exposed.sum()),
        n_exposed_108=int((m.pilot_exposed & m.isc_108).sum()), n_listing=int(m.listing_only.sum()),
        sites121=m[m.primary_121].groupby("site").size().to_dict(), sites108=m[m.isc_108].groupby("site").size().to_dict(),
        sites107=m[m.strict_107].groupby("site").size().to_dict(),
        sites_exposed=m[m.pilot_exposed].groupby("site").size().to_dict())
    V["sens"] = {c: T[f"b_nested{c}_sensitivity"] for c in ("107", "108")}
    return V, T


# ---------------------------------------------------------------------------------------------------------------
# 3. tables
# ---------------------------------------------------------------------------------------------------------------
def site_str(d):
    return ", ".join(f"{k.replace('HBNsite', '')} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


def build_cohorts(V, T):
    c7 = T["7a_cohort_accounting"].set_index("cohort")
    M = V["membership"]
    gs = lambda d, s: int(d.get(f"HBNsite{s}", 0))  # noqa: E731
    rows = []
    for name, tier in [("historical methodological 60", "historical exploratory (Stages 1-4)"),
                       ("development 449", "development (all selection; nested CV)"),
                       ("confirmation 389", "nonoverlapping reliability confirmation (part of development)"),
                       ("emotion-aware clinical 425", "development (clinical models)")]:
        r = c7.loc[name]
        rows.append(dict(cohort=name, n=int(r.n), RU=int(r.RU), CBIC=int(r.CBIC), CUNY=0, definition=r.definition,
                         role=r.role, evidence_tier=tier, overlap=r.overlap, status=r.status,
                         roster_sha256=r.roster_sha256, source=f"{S7A}/cohort_accounting.tsv"))
    rows.append(dict(cohort="final-model training 449", n=449, RU=266, CBIC=183, CUNY=0,
                     definition="development 449 (all participants)", role="training of the seven locked benchmark models",
                     evidence_tier="development", overlap="identical to development 449",
                     status="used only for fitting final models", roster_sha256=V["registry"]["training"]["roster_ids_sha256"],
                     source=f"{BEN}/final_model_registry.json"))
    for key, name, role, tier, sha_ in [
            ("sites121", "benchmark reserve 121 (primary)", "sole primary inferential benchmark cohort",
             "locked held-out participant evaluation within HBN", "5992b548f95dada9df9ca28fb9885afc2346999cb3e94f8756f11b58ba462d36"),
            ("sites108", "ISC-admitted 108 (descriptive)", "overlapping descriptive sensitivity subset",
             "descriptive sensitivity (not replication)", "47f8addef658f2d800013dc8a1d5c9693474ae29216b54b7460326f56fa04c89"),
            ("sites107", "no identified prior pilot exposure 107 (descriptive)", "overlapping descriptive sensitivity subset",
             "descriptive sensitivity (not replication)", "d4b902ce21b93fce4b415a403dba2edb2bb8dcc207d125a4b3b113af3e4e5d3d"),
            ("sites_exposed", "pilot-exposed reserve participants 14", "disclosed historical methodological pilot exposure",
             "disclosure", "-")]:
        d = M[key]
        rows.append(dict(cohort=name, n=sum(d.values()), RU=gs(d, "RU"), CBIC=gs(d, "CBIC"), CUNY=gs(d, "CUNY"),
                         definition={"sites121": "metadata/stage4_predictive_benchmark_v01.json reserve",
                                     "sites108": "ISC plan 7793951 eligible benchmark_reserve",
                                     "sites107": "121 minus 14 pilot-processed (audit 10184263 participant_exposure.tsv)",
                                     "sites_exposed": "11 Stage 3 representation pilot + 3 preprocessing/QC pilots"}[key],
                         role=role, evidence_tier=tier,
                         overlap={"sites121": "overlap with 449 = 0", "sites108": "subset of 121",
                                  "sites107": f"subset of 121; 107∩108 = {M['n107_108']}",
                                  "sites_exposed": f"subset of 121; {M['n_exposed_108']} in the 108"}[key],
                         status="images read once, in job 10188138 phase C only" if key != "sites_exposed" else "disclosed",
                         roster_sha256=sha_, source=f"{BEN}/sensitivity_cohort_membership.tsv"))
    return pd.DataFrame(rows)


def build_representation_summary(V, T):
    irs, rft, perf, dni = V["irs"], V["rft"], V["bperf"], V["dev_ni"]
    comp7 = T["7a_spatial_compactness_summary"].set_index("representation")
    bcomp = T["b_spatial_compactness_summary"].set_index("representation")
    reg = T["7a_representation_registry"].set_index("representation")
    m389 = T["s2b_matched"]
    xs = T["7a_cross_site_generalization_summary"]
    rows = []
    reps = ["G0", "G0m", "G2", "G4", "G6", "G8", "G9", "G12", "D4", "D6", "D8", "F", "M", "A4"]
    for r in reps:
        d = dict(representation=r, family=reg.loc[r, "family"] if r in reg.index else "",
                 definition=reg.loc[r, "definition"] if r in reg.index else "")
        c = comp7.loc[r] if r in comp7.index else None
        d.update(grid=c.grid_shape if c is not None else ("63 regions" if r == "A4" else ""),
                 full_grid_samples=c.full_grid_voxels if c is not None else np.nan,
                 full_grid_reduction=c.full_grid_reduction if c is not None else np.nan,
                 dev_valid_samples_median=c.valid_samples_median if c is not None else np.nan)
        for k in ["within_signed_agreement", "across_voxel_signed_agreement", "regional_signed_agreement",
                  "signed_rms_retention", "between_person_variance_retention", "normalized_disagreement",
                  "opposite_subset_fidelity", "identification_accuracy", "paired_accuracy_matched389", "paired_accuracy_449"]:
            d[k] = irs.loc[r, k] if r in irs.index else np.nan
        if r in rft.index:
            d["disagreement_variance_ratio_median"] = rft.loc[r, "error_variance_ratio_median"]
            d["disagreement_variance_ratio_total"] = rft.loc[r, "error_variance_ratio_total"]
            d["between_variance_reduction_fold"] = rft.loc[r, "between_variance_reduction_fold"]
        mm = m389[(m389.cohort == "full_449") & (m389.representation == r)]
        if len(mm):
            d["paired_accuracy_449_ci95_low"], d["paired_accuracy_449_ci95_high"] = mm.ci95_low.iloc[0], mm.ci95_high.iloc[0]
        if r in dni.index:
            d["paired_accuracy_449"] = dni.loc[r, "processed_paired_accuracy"]
            d["dev_NI_vs_G0m_adjusted_lower_bonf9"] = dni.loc[r, "adjusted_one_sided_lower"]
            d["dev_NI_vs_G0m_decision"] = dni.loc[r, "noninferiority"]
        if r == "A4":
            d["paired_accuracy_449"] = V["cor"].loc["A4", "paired_ordering_accuracy"]
            d["paired_accuracy_449_ci95_low"] = V["cor"].loc["A4", "paired_ordering_accuracy_ci_low"]
            d["paired_accuracy_449_ci95_high"] = V["cor"].loc["A4", "paired_ordering_accuracy_ci_high"]
        if r == "G0m":
            d["paired_accuracy_449"] = dni["reference_paired_accuracy"].iloc[0]
        for sch in ("RU_to_CBIC", "CBIC_to_RU"):
            key = "A4 (corrected 5A)" if r == "A4" else r
            x = xs[(xs.representation == key) & (xs.scheme == sch)]
            d[f"dev_cross_site_{sch}_paired_accuracy"] = x.paired_accuracy.iloc[0] if len(x) else np.nan
        br = "G8/B" if r == "G8" else r
        if br in perf.index:
            p = perf.loc[br]
            d.update(benchmark_paired_accuracy=p.paired_ordering_accuracy, benchmark_ci95_low=p.paired_accuracy_ci95_low,
                     benchmark_ci95_high=p.paired_accuracy_ci95_high, benchmark_auroc=p.auroc,
                     benchmark_balanced_accuracy=p.balanced_accuracy, benchmark_ranking_loss=p.ranking_loss)
        if br in bcomp.index:
            d["benchmark_valid_samples_median"] = bcomp.loc[br, "benchmark_valid_samples_median"]
            d["model_input_features"] = bcomp.loc[br, "model_input_features"]
            d["classifier_dimensionality"] = bcomp.loc[br, "classifier_dimensionality"]
        rows.append(d)
    df = pd.DataFrame(rows)
    df["source"] = (f"{S7A}/integrated_representation_summary.tsv; {S5B}/primary_noninferiority.tsv; "
                    f"{COR}/corrected_performance_summary.tsv; {BEN}/benchmark_performance_summary.tsv")
    return df


def build_benchmark_summary(V, T):
    rows = []
    for r in V["bperf"].reset_index().itertuples(index=False):
        rows.append(dict(kind="performance", cohort="primary_121", item=r.representation, n=r.n_participants,
                         estimate=r.paired_ordering_accuracy, ci95_low=r.paired_accuracy_ci95_low,
                         ci95_high=r.paired_accuracy_ci95_high, auroc=r.auroc, balanced_accuracy=r.balanced_accuracy,
                         ranking_loss=r.ranking_loss, adjusted_lower_bonf3=np.nan, adjusted_upper_companion=np.nan,
                         discordant=np.nan, processed_better=np.nan, reference_better=np.nan, decision="",
                         inferential_status="primary cohort; descriptive per-representation estimate",
                         source=f"{BEN}/benchmark_performance_summary.tsv"))
    for c, r in V["bni"].iterrows():
        rows.append(dict(kind="primary noninferiority", cohort="primary_121", item=c, n=r.n_common, estimate=r.difference,
                         ci95_low=r.ci95_two_sided_low, ci95_high=r.ci95_two_sided_high, auroc=np.nan,
                         balanced_accuracy=np.nan, ranking_loss=np.nan, adjusted_lower_bonf3=r.bonferroni3_one_sided_lower,
                         adjusted_upper_companion=r.bonferroni3_one_sided_upper_companion,
                         discordant=r.discordant_participants, processed_better=r.processed_better,
                         reference_better=r.reference_better, decision=r.decision,
                         inferential_status="PRIMARY CONFIRMATORY (margin 0.03; one-sided Bonferroni over 3); 95% CI nominal, not multiplicity-adjusted",
                         source=f"{BEN}/primary_noninferiority.tsv"))
    for r in T["b_secondary_comparisons"].itertuples(index=False):
        rows.append(dict(kind="secondary comparison", cohort="primary_121", item=r.contrast, n=r.n_common,
                         estimate=r.difference, ci95_low=r.ci95_two_sided_low, ci95_high=r.ci95_two_sided_high,
                         auroc=np.nan, balanced_accuracy=np.nan, ranking_loss=np.nan, adjusted_lower_bonf3=np.nan,
                         adjusted_upper_companion=np.nan, discordant=r.discordant_participants,
                         processed_better=r.processed_better, reference_better=r.reference_better, decision="",
                         inferential_status="descriptive secondary (nominal CI; not in the confirmatory family)",
                         source=f"{BEN}/secondary_comparisons.tsv"))
    for c in ("108", "107"):
        lab = "isc_108" if c == "108" else "strict_107"
        for r in V["sens"][c].itertuples(index=False):
            isrep = r.kind == "representation"
            rows.append(dict(kind=f"sensitivity {r.kind}", cohort=lab, item=r.item, n=r.n,
                             estimate=r.paired_ordering_accuracy if isrep else r.difference,
                             ci95_low=r.ci95_low, ci95_high=r.ci95_high,
                             auroc=r.auroc if isrep else np.nan, balanced_accuracy=r.balanced_accuracy if isrep else np.nan,
                             ranking_loss=r.ranking_loss if isrep else np.nan, adjusted_lower_bonf3=np.nan,
                             adjusted_upper_companion=np.nan, discordant=r.discordant, processed_better=r.processed_better,
                             reference_better=r.reference_better, decision="",
                             inferential_status="descriptive overlapping subset; same predictions; no PASS/FAIL; not replication",
                             source=f"{BEN}/nested{c}_sensitivity.tsv"))
    for r in T["b_site_specific_metrics"].itertuples(index=False):
        rows.append(dict(kind="site", cohort=r.site, item=r.representation, n=r.n, estimate=r.paired_ordering_accuracy,
                         ci95_low=np.nan, ci95_high=np.nan, auroc=r.auroc, balanced_accuracy=r.balanced_accuracy,
                         ranking_loss=r.ranking_loss, adjusted_lower_bonf3=np.nan, adjusted_upper_companion=np.nan,
                         discordant=np.nan, processed_better=np.nan, reference_better=np.nan, decision="",
                         inferential_status=r.note, source=f"{BEN}/site_specific_metrics.tsv"))
    return pd.DataFrame(rows)


def V_keys(V, T):
    """Collect every number quoted in the narrative from full-precision sources."""
    K = {}
    ni, perf, dni = V["bni"], V["bperf"], V["dev_ni"]
    for c in ORIENT:
        r = ni.loc[c]
        K[c] = dict(diff=r.difference, lo=r.bonferroni3_one_sided_lower, up=r.bonferroni3_one_sided_upper_companion,
                    cil=r.ci95_two_sided_low, cih=r.ci95_two_sided_high, disc=int(r.discordant_participants),
                    pb=int(r.processed_better), rb=int(r.reference_better), dec=r.decision, n=int(r.n_common),
                    proc=r.processed_paired_accuracy, ref=r.reference_paired_accuracy)
    for rep in perf.index:
        p = perf.loc[rep]
        K["b_" + rep] = dict(acc=p.paired_ordering_accuracy, lo=p.paired_accuracy_ci95_low, hi=p.paired_accuracy_ci95_high,
                             auc=p.auroc, bal=p.balanced_accuracy, rl=p.ranking_loss,
                             rpm=p.proportion_predicted_movie if "proportion_predicted_movie" in p else np.nan)
    for rep in dni.index:
        K["d_" + rep] = dict(acc=dni.loc[rep, "processed_paired_accuracy"], diff=dni.loc[rep, "difference"],
                             lo=dni.loc[rep, "adjusted_one_sided_lower"], dec=dni.loc[rep, "noninferiority"])
    K["d_G0m"] = dict(acc=dni["reference_paired_accuracy"].iloc[0])
    cor = V["cor"]
    for a in ["A1", "A3b", "A4", "A5", "A8", "A10a", "A10b", "A6s1", "A6s2", "A6s3", "A2", "A7", "A9", "A3a"]:
        K["c_" + a] = dict(acc=cor.loc[a, "paired_ordering_accuracy"], lo=cor.loc[a, "paired_ordering_accuracy_ci_low"],
                           hi=cor.loc[a, "paired_ordering_accuracy_ci_high"], auc=cor.loc[a, "auroc"])
    K["C3"] = dict(diff=V["C3"].difference, lo=V["C3"].adj_ci_low, hi=V["C3"].adj_ci_high, status=V["cstatus"]["C3"])
    fs = V["fs"]
    for d in fs.index:
        K["fs_" + d] = dict(g=fs.loc[d, "matched_gaussian"], diff=fs.loc[d, "difference"],
                            lo=fs.loc[d, "adjusted_one_sided_lower"], dec=fs.loc[d, "noninferiority_vs_prefilter"],
                            red=fs.loc[d, "full_grid_compression"])
    irs, rft = V["irs"], V["rft"]
    for r in irs.index:
        K["r_" + r] = {k: irs.loc[r, k] for k in irs.columns if k not in ("role", "support")}
    for r in rft.index:
        K["t_" + r] = {k: rft.loc[r, k] for k in rft.columns if k != "quantity_type"}
    bc = T["b_spatial_compactness_summary"].set_index("representation")
    K["d8_grid"], K["native_grid"] = int(bc.loc["D8", "full_grid_samples"]), int(bc.loc["G0", "full_grid_samples"])
    K["d8_red"] = bc.loc["D8", "full_grid_reduction_vs_native"]
    K["d8_valid_red"] = bc.loc["D8", "valid_support_reduction_vs_G0_median"]
    K["d8_valid"] = bc.loc["D8", "benchmark_valid_samples_median"]
    dv = T["b_development_benchmark_comparison"].set_index("quantity")
    K["devbench"] = dv
    sens = {}
    for c in ("108", "107"):
        s = V["sens"][c]
        for r in s.itertuples(index=False):
            sens[(c, r.item)] = r
    K["sens"] = sens
    st = T["b_site_specific_metrics"]
    K["site"] = st
    xs = T["7a_cross_site_generalization_summary"]
    K["xs"] = xs
    return K


def build_claims(V, T, K):
    P = []
    B7A = f"{S7A}/integrated_representation_summary.tsv"

    def add(cid, section, tier, claim, evidence, source, job, cohort, metric, estimate, ci, status, limits, suit):
        P.append(dict(claim_id=cid, section=section, evidence_tier=tier, claim=claim, supporting_evidence=evidence,
                      source_path=source, job=job, cohort=cohort, metric_definition=metric, estimate=estimate,
                      confidence_interval=ci, statistical_status=status, limitations=limits, manuscript_suitability=suit))

    s2c = T["s2b_contrasts"]
    p3 = one(s2c, family="B_filtering_matched_support", endpoint="P3", contrast="G12 - G0m", primary=True)
    p6 = one(s2c, family="B_filtering_matched_support", endpoint="P6", contrast="G12 - G0m", primary=True)
    g12, d8, g0m = K["r_G12"], K["r_D8"], K["r_G0m"]
    t12 = K["t_G12"]
    PA = "paired ordering accuracy: fraction of participants whose Movie image receives a higher Movie logit than their Rest image (ties 0.5)"
    # ---- development / confirmation (supported) ----
    add("DEV-01", "supported", "nonoverlapping reliability confirmation (389; within development)",
        "Mask-aware Gaussian filtering increases within-participant split-half agreement of signed Movie−Rest PSC-SD maps relative to the matched-support original G0m.",
        f"G12 {g12['within_signed_agreement']:.3f} vs G0m {g0m['within_signed_agreement']:.3f}; difference {p3.difference:+.4f}",
        f"{S2B}/primary_reliability_contrasts.tsv", "9868863 (+ resume 9874000)", "confirmation 389",
        "median within-participant Spearman between distributed alternating-block temporal subsets (signed change)",
        f"{p3.difference:.4f}", f"Bonferroni-adjusted {p3.adj_low:.4f} to {p3.adj_high:.4f}", "supported increase (family B, primary)",
        "within-session split-half, not test–retest; smoothing adds spatial autocorrelation", "main text")
    add("DEV-02", "supported", "nonoverlapping reliability confirmation (389; within development)",
        "Gaussian filtering increases across-participant voxelwise agreement of signed change maps relative to G0m.",
        f"G12 {g12['across_voxel_signed_agreement']:.3f} vs G0m {g0m['across_voxel_signed_agreement']:.3f}",
        f"{S2B}/primary_reliability_contrasts.tsv", "9868863 (+ resume 9874000)", "confirmation 389",
        "median over sampled coordinates of across-participant Spearman between subsets (signed change)",
        f"{p6.difference:.4f}", f"Bonferroni-adjusted {p6.adj_low:.4f} to {p6.adj_high:.4f}", str(p6.classification),
        "fixed coordinate sample; CIs from bounded subset", "main text")
    add("DEV-03", "supported", "nonoverlapping reliability confirmation (389; descriptive derived quantities)",
        "Agreement gains coincide with strong attenuation: G12 retains about 24% of the original between-person variance; disagreement variance falls about 49-fold by median per-coordinate ratio and about 25-fold using total variances, while between-person variance falls about 4.2-fold. These three ratios are distinct quantities.",
        f"G12 between-person variance retention {t12['between_person_variance_retention']:.4f}; disagreement ratio median {t12['error_variance_ratio_median']:.4f} (fold {t12['error_variance_reduction_fold_median']:.2f}); total {t12['error_variance_ratio_total']:.4f} (fold {t12['error_variance_reduction_fold_total']:.2f}); between-variance fold {t12['between_variance_reduction_fold']:.2f}",
        f"{S7A}/reliability_fidelity_tradeoffs.tsv", "10111715 (from 9868863)", "confirmation 389",
        "error variance var(A−B)/2 and between-person variance var((A+B)/2) per coordinate, relative to G0m", "see evidence",
        "not available (derived descriptive)", "descriptively supported (no inferential test)",
        "removed variation is neither shown to be noise nor shown to be neural", "main text")
    add("DEV-04", "supported", "development nested cross-validation (449)",
        "In development nested cross-validation, G12 and D8 were noninferior to G0m for paired ordering accuracy (margin 0.03; one-sided Bonferroni over 9).",
        f"G12 {K['d_G12']['acc']:.4f}, D8 {K['d_D8']['acc']:.4f} vs G0m {K['d_G0m']['acc']:.4f}; adjusted lower bounds {K['d_G12']['lo']:+.4f} / {K['d_D8']['lo']:+.4f}",
        f"{S5B}/primary_noninferiority.tsv", "9852405", "development 449",
        PA, f"G12 {K['d_G12']['diff']:+.4f}; D8 {K['d_D8']['diff']:+.4f}", "one-sided adjusted lower bounds above −0.03",
        "PASS (development family of 9)",
        "selection-conditional (G12 and D8 selected mechanically from this family); not confirmed in the locked benchmark; noninferiority is not equivalence",
        "main text (explicitly labelled development)")
    add("DEV-05", "supported", "development nested cross-validation (449)",
        "In development data, evaluating D8 on its 8-mm lattice did not reduce paired ordering accuracy relative to its G12 prefilter (filtering-versus-sampling comparison).",
        f"D8−G12 difference {K['fs_D8']['diff']:+.4f}; adjusted lower {K['fs_D8']['lo']:+.4f}",
        f"{S5B}/filtering_vs_sampling_contrasts.tsv", "9852405", "development 449", PA, f"{K['fs_D8']['diff']:+.4f}",
        "one-sided adjusted lower bound", f"{K['fs_D8']['dec']} (development, secondary family of 3)",
        "D8 equals G12 exactly at sampled coordinates; this is not independent evidence; benchmark D8−G12 not established",
        "main text (development)")
    add("DEV-06", "supported", "development nested cross-validation (449; corrected 9894342)",
        "Corrected anatomical regional mean/RMS summaries (A4; 126 features) carry strong Rest/Movie information.",
        f"A4 paired accuracy {K['c_A4']['acc']:.4f}; permutation p = {V['perm_p']:.4f} (200 permutations)",
        f"{COR}/corrected_performance_summary.tsv", "9894342", "development 449", PA,
        f"{K['c_A4']['acc']:.4f}", ci3(K['c_A4']['lo'], K['c_A4']['hi']), "supported (corrected)",
        "atlas-orientation corrected; original misindexed values superseded", "main text")
    for cid, cc, text in [("DEV-07", "C2", "Corrected anatomical regional summaries outperform global intensity summaries (A4 − A3b)."),
                          ("DEV-08", "C4", "Within-stratum spatial arrangement contributes to voxel-PCA condition information (A5 − within-stratum shuffled A6)."),
                          ("DEV-09", "C5", "Anatomical features add condition information beyond technical and nonspatial intensity features (A8 − A7)."),
                          ("DEV-10", "C6", "Voxel PCA adds condition information beyond technical and nonspatial intensity features (A9 − A7).")]:
        r = one(T["cor_contrasts"], contrast=cc, endpoint="paired_ordering_accuracy")
        add(cid, "supported", "development nested cross-validation (449; corrected 9894342)", text,
            f"difference {r.difference:+.4f}; folds positive {r.folds_positive}/{r.folds}",
            f"{COR}/corrected_primary_contrasts.tsv", "9894342", "development 449", PA, f"{r.difference:+.4f}",
            f"Bonferroni-adjusted {r.adj_ci_low:.4f} to {r.adj_ci_high:.4f}", V["cstatus"][cc],
            "C4 shuffle strata include one large outside-atlas stratum (~59% of union voxels)" if cc == "C4" else "development only",
            "main text")
    add("DEV-11", "supported", "historical 60 and confirmation 389 (descriptive)",
        "Directional findings from the historical 60-person investigation (agreement rises and amplitude/opposite-subset fidelity fall with smoothing) recur in the nonoverlapping 389-person confirmation cohort.",
        "see historical_confirmation_comparison.tsv and Stage 4 consolidation", f"{S7A}/historical_confirmation_comparison.tsv",
        "9335499/9335500/9335501; 9868863", "historical 60; confirmation 389", "multiple endpoints", "see source", "-",
        "descriptively supported", "cohorts differ in normalization and subset policy; same development pool; not test–retest",
        "main text / supplement")
    add("DEV-12", "supported", "nonoverlapping reliability confirmation (389)",
        "Within-site participant identification remains at ceiling for all representations.",
        f"G0m {g0m['identification_accuracy']:.4f}; G12 {g12['identification_accuracy']:.4f}; D8 {d8['identification_accuracy']:.4f}",
        f"{S2B}/participant_identification.tsv", "9868863", "confirmation 389", "within-site top-1 identification (Pearson similarity)",
        "see evidence", "-", "descriptively supported",
        "ceiling; identification is not evidence of clinically relevant traits; stable patterns may be non-neural", "supplement")
    add("DEV-13", "supported", "technical (historical 60)",
        "Production PSC-SD maps were reproduced bitwise from the 4D recordings for the 60-person methodological cohort.",
        "120/120 maps bitwise identical; max |error| 0", f"{S1}/report.md", "9335499", "historical 60",
        "bitwise comparison of reproduced vs production maps", "120/120", "-", "verified", "computational reproduction only",
        "methods")
    # ---- locked benchmark (supported) ----
    accs = [K["b_" + r]["acc"] for r in V["bperf"].index]
    los = [K["b_" + r]["lo"] for r in V["bperf"].index]
    add("BEN-01", "supported", "locked held-out participant evaluation (121)",
        "All seven frozen representations, trained once on the development 449, show strong Rest/Movie paired ordering in the 121 held-out benchmark participants.",
        f"paired accuracy range {min(accs):.3f}–{max(accs):.3f}; lowest 95% CI bound {min(los):.3f}",
        f"{BEN}/benchmark_performance_summary.tsv", "10188138", "benchmark 121", PA,
        f"{min(accs):.3f}–{max(accs):.3f}", f"lower bounds ≥ {min(los):.3f} (nominal 95%)", "supported (descriptive estimates; well above 0.5)",
        "within-HBN held-out participants with disclosed pilot exposure; not external validation; conditional on fitted models",
        "main text")
    b = K["b_D8"]
    add("BEN-02", "supported", "locked held-out participant evaluation (121)",
        f"D8 (14,812 full-grid samples; ~60.94-fold full-grid reduction) retains strong held-out condition discrimination.",
        f"D8 paired accuracy {b['acc']:.4f} (95% CI {ci3(b['lo'], b['hi'])})", f"{BEN}/benchmark_performance_summary.tsv",
        "10188138", "benchmark 121", PA, f"{b['acc']:.4f}", ci3(b["lo"], b["hi"]), "supported (descriptive)",
        "formal noninferiority to G0m NOT ESTABLISHED (see BEN-I1)", "main text")
    a = K["b_A4"]
    add("BEN-03", "supported", "locked held-out participant evaluation (121)",
        "Corrected A4 had the highest observed benchmark paired ordering accuracy.",
        f"A4 {a['acc']:.4f} (95% CI {ci3(a['lo'], a['hi'])}); 108: {K['sens'][('108', 'A4')].paired_ordering_accuracy:.4f}; 107: {K['sens'][('107', 'A4')].paired_ordering_accuracy:.4f}",
        f"{BEN}/benchmark_performance_summary.tsv", "10188138", "benchmark 121 (108, 107 descriptive)", PA,
        f"{a['acc']:.4f}", ci3(a["lo"], a["hi"]), "descriptive (highest observed; no formal superiority test)",
        "A4 vs voxel comparisons are secondary nominal CIs outside the confirmatory family", "main text")
    # ---- inconclusive ----
    for i, c in enumerate(["D8-G0m", "G12-G0m", "D8-G12"], 1):
        k = K[c]
        add(f"BEN-I{i}", "inconclusive", "locked held-out participant evaluation (121) — PRIMARY CONFIRMATORY",
            f"{c.replace('-', ' is noninferior to ')} within 0.03 paired-accuracy units in the locked benchmark.",
            f"difference {k['diff']:+.4f}; Bonferroni-3 one-sided lower bound {k['lo']:+.4f} (≤ −0.03); upper companion {k['up']:+.4f}; discordant {k['disc']} ({k['pb']} processed better / {k['rb']} reference better)",
            f"{BEN}/primary_noninferiority.tsv", "10188138", "benchmark 121", "difference in paired ordering accuracy (processed − reference)",
            f"{k['diff']:+.4f}", f"nominal 95% {k['cil']:+.4f} to {k['cih']:+.4f} (not multiplicity-adjusted); adjusted lower {k['lo']:+.4f}",
            "NOT ESTABLISHED (inconclusive; inferiority not shown)",
            "few discordant participants; contrast estimates also differ from development estimates; not attributable to sample size alone",
            "main text (must be reported)")
    add("DEV-I1", "inconclusive", "development nested cross-validation (449; corrected)",
        "Voxel-level images add condition information beyond corrected regional summaries (C3: A5 − A4).",
        f"difference {K['C3']['diff']:+.4f}", f"{COR}/corrected_primary_contrasts.tsv", "9894342", "development 449", PA,
        f"{K['C3']['diff']:+.4f}", f"Bonferroni-adjusted {K['C3']['lo']:.4f} to {K['C3']['hi']:.4f}", str(K["C3"]["status"]),
        "neither superiority nor equivalence", "main text")
    add("DEV-I2", "inconclusive", "development nested cross-validation (449)",
        "D6 is noninferior to its matched prefilter G9.",
        f"difference {K['fs_D6']['diff']:+.4f}; adjusted lower {K['fs_D6']['lo']:+.4f}", f"{S5B}/filtering_vs_sampling_contrasts.tsv",
        "9852405", "development 449", PA, f"{K['fs_D6']['diff']:+.4f}", f"adjusted lower {K['fs_D6']['lo']:+.4f}",
        "not established (D6-versus-G9 exception; not shown inferior)", "development only", "main text / supplement")
    add("DEV-I3", "inconclusive", "development cross-site (RU↔CBIC; descriptive)",
        "Compact representations transfer across sites without loss relative to G0m.",
        "Stage 5B transfer asymmetric: G12/D8 −0.027 RU→CBIC, +0.053/+0.060 CBIC→RU; fixed-threshold portability limited",
        f"{S7A}/cross_site_generalization_summary.tsv", "9852405 / 9894342", "development 449 (two sites)",
        "paired ordering accuracy after training on one site and testing on the other", "see evidence", "-",
        "descriptive only; no formal cross-site noninferiority", "two sites only", "main text (descriptive)")
    add("BEN-I4", "inconclusive", "locked benchmark site subgroup (CUNY n = 4)",
        "Compact representations generalize to an unseen acquisition site.",
        "CUNY n = 4 in the 121 (2 in the 107); CUNY absent from training", f"{BEN}/site_specific_metrics.tsv", "10188138",
        "benchmark CUNY 4", PA, "see site table", "-", "not established (insufficient sample)", "anecdotal", "limitations only")
    s = K["sens"]
    add("BEN-I5", "inconclusive", "descriptive overlapping sensitivity subsets (108, 107)",
        "No sensitivity subset reverses the sign of the primary contrast estimates, although G12 versus G0m equals zero in the 107-person subset. (Wording correction: replaces the locked-benchmark registry phrase 'agree in direction'.)",
        f"108: D8−G0m {s[('108', 'D8-G0m')].difference:+.4f}, G12−G0m {s[('108', 'G12-G0m')].difference:+.4f}, D8−G12 {s[('108', 'D8-G12')].difference:+.4f}; 107: {s[('107', 'D8-G0m')].difference:+.4f}, {s[('107', 'G12-G0m')].difference:+.4f}, {s[('107', 'D8-G12')].difference:+.4f}",
        f"{BEN}/sensitivity_cohort_comparison.tsv", "10188138", "ISC 108; strict 107 (overlapping subsets of the 121)",
        "difference in paired ordering accuracy", "see evidence", "descriptive CIs only", "descriptive; no PASS/FAIL; cannot override primary inference",
        "same predictions; overlapping participants; not independent replications", "supplement")
    for i, c in enumerate(["A4-G0", "A4-D8", "A4-G12"], 6):
        r = one(T["b_secondary_comparisons"], contrast=c)
        add(f"BEN-I{i}", "inconclusive", "locked benchmark secondary comparison (descriptive)",
            f"A4 is formally superior to {c.split('-')[1]}.",
            f"difference {r.difference:+.4f}; nominal 95% CI {r.ci95_two_sided_low:+.4f} to {r.ci95_two_sided_high:+.4f}",
            f"{BEN}/secondary_comparisons.tsv", "10188138", "benchmark 121", "difference in paired ordering accuracy",
            f"{r.difference:+.4f}", f"nominal {r.ci95_two_sided_low:+.4f} to {r.ci95_two_sided_high:+.4f} (not adjusted; not confirmatory)",
            "descriptive only; no formal superiority claim", "not prespecified as confirmatory; no multiplicity control",
            "may be reported descriptively")
    # ---- unsupported ----
    U = [
        ("UNS-01", "D8 is an established noninferior replacement for G0m in unseen participants.", "primary benchmark D8−G0m NOT ESTABLISHED"),
        ("UNS-02", "The benchmark shows that D8 or G12 is equivalent to G0m.", "noninferiority was not established; a small observed difference is not equivalence; no equivalence test was performed"),
        ("UNS-03", "The benchmark shows that D8 or G12 is inferior to G0m.", "failure to establish noninferiority is not evidence of inferiority; upper companion bounds exceed −0.03"),
        ("UNS-04", "A larger benchmark would necessarily establish noninferiority.", "observed contrasts also shifted from development estimates; precision alone does not determine the outcome"),
        ("UNS-05", "The nominal 95% intervals are multiplicity-adjusted.", "only the one-sided Bonferroni-3 bounds are adjusted"),
        ("UNS-06", "The locked benchmark is external validation or shows generalization to other datasets or unseen sites.", "within-HBN held-out participants; disclosed historical preprocessing and methodological pilot exposure; CUNY n = 4"),
        ("UNS-07", "The 108- and 107-person analyses are independent replications, or they 'agree in direction'.", "overlapping subsets of the same 121 using the same predictions; G12−G0m = 0 in the 107"),
        ("UNS-08", "The variation removed by smoothing is noise (or is neural signal).", "neither is identified by these data"),
        ("UNS-09", "Within-session split-half agreement is test–retest reliability.", "no repeated sessions were analysed"),
        ("UNS-10", "Multiscale smoothing improves psychopathology prediction, or smoothing caused weak clinical prediction.", "Stage 6 retained models were not a controlled comparison across the G0/G4/G8/G12/D8 family"),
        ("UNS-11", "Strong condition discrimination implies strong clinical utility.", "retained clinical models have R² ≤ 0.053"),
        ("UNS-12", "One representation is universally optimal; a composite quality score ranks representations.", "dimensions are reported separately by design"),
        ("UNS-13", "The representations preserve total biological or Shannon information.", "only specific, operationally defined quantities were measured"),
        ("UNS-14", "A4 is formally superior to all voxel representations.", "secondary nominal CIs; not part of the confirmatory family"),
        ("UNS-15", "1/121 is the minimum statistically detectable effect.", "1/121 is the change in mean paired accuracy when one full-credit participant changes from incorrect to correct; ties earn half credit"),
        ("UNS-16", "Paired ordering accuracy is ordinary standalone image classification accuracy.", "paired ordering compares each participant's own two images; fixed-threshold metrics are reported separately"),
        ("UNS-17", "This is the first or a novel study of its kind.", "requires verified literature review; no novelty claim is made"),
        ("UNS-18", "The 107-person subset is untouched or pristine.", "described only as having no identified prior methodological pilot exposure; all reserve images were preprocessed historically"),
        ("UNS-19", "Spatial-sample reduction equals file compression or classifier-dimensionality reduction.", "full-grid samples, valid samples, PCA dimensionality and file bytes are distinct quantities"),
    ]
    for cid, claim, why in U:
        add(cid, "unsupported", "-", claim, why, "-", "-", "-", "-", "-", "-", "UNSUPPORTED — must not appear as an established conclusion",
            why, "must not appear (may be stated only as a limitation or negation)")
    return pd.DataFrame(P)


def build_limitations(T, K, V):
    lim = T["7a_limitations_registry"].copy()
    lim["source"] = f"{S7A}/limitations_registry.tsv"
    lim.loc[lim.limitation_id == "L15", "limitation"] = (
        "Reserve images were preprocessed and integrity-checked historically and ISC maps were computed for 108 reserve "
        "participants; 14 reserve participants were processed in pre-split pilots (11 representation pilot, 3 "
        "preprocessing/QC). The benchmark is a locked held-out participant evaluation within HBN, not external validation.")
    lim.loc[lim.limitation_id == "L15", "source"] = f"{AUD}/benchmark_independence_audit.md (updated in Stage 7B)"
    M = V["membership"]
    new = [
        ("L17", "benchmark", f"Primary noninferiority not established for all three comparisons; adjusted lower bounds {K['D8-G0m']['lo']:+.4f}, {K['G12-G0m']['lo']:+.4f}, {K['D8-G12']['lo']:+.4f} versus margin −0.03."),
        ("L18", "benchmark", f"Limited precision: discordant participants {K['D8-G0m']['disc']}, {K['G12-G0m']['disc']} and {K['D8-G12']['disc']} of 121; one full-credit participant changes mean paired accuracy by 1/121 ≈ 0.0083 (ties earn 0.5)."),
        ("L19", "benchmark", "Benchmark contrast estimates differ from development estimates (D8−G0m +0.0401 → −0.0083; G12−G0m +0.0401 → +0.0083; D8−G12 0.0000 → −0.0165); development estimates were selection-conditional."),
        ("L20", "benchmark", "Benchmark confidence intervals are conditional on the fitted development-trained models (participant resampling only)."),
        ("L21", "benchmark", f"Site composition: training RU/CBIC only; benchmark RU {M['sites121'].get('HBNsiteRU', 0)}, CBIC {M['sites121'].get('HBNsiteCBIC', 0)}, CUNY {M['sites121'].get('HBNsiteCUNY', 0)}; CUNY results are anecdotal."),
        ("L22", "benchmark", "Sensitivity subsets (108, 107) overlap the primary cohort and reuse the same predictions; descriptive only."),
        ("L23", "independence", "Rejecting alternative representations in the Stage 3 pilot (including 11 reserve participants) and retaining the original representation was a methodological selection decision."),
        ("L24", "independence", "During the independence audit, a demographics-file preview incidentally displayed one internalizing value for one development participant; no outcome values were accessed during the benchmark."),
        ("L25", "threshold", "At the fixed logit-0 threshold G0/G0m classify 31–36% of Rest images as Movie versus ~19–20% for G8–A4; fixed-threshold metrics are less portable than paired ordering."),
        ("L26", "preprocessing", "The frozen production policy file (sha 95ac01cb…) retains an internal status label 'PROPOSED_NOT_PRODUCTION_APPROVED' although its hash is pinned by the production implementation; thresholds were described there as provisional."),
        ("L27", "condition", "A single Rest-versus-Movie contrast within one dataset (HBN); children and adolescents; generalization to other tasks, ages or scanners is untested."),
        ("L28", "reproducibility", "Several intermediate caches (multiscale cache, ISC bank arrays, validation arrays) were deleted on 2026-12-11; they are regenerable from preserved scripts and configurations but were not regenerated."),
        ("L29", "statistics", "Stage 2B used separate statistical families per endpoint; Stage 5A/5B and the benchmark used their own prespecified families; families are not pooled and no cross-stage multiplicity correction exists."),
        ("L30", "literature", "Discussion, abstract and conclusion are provisional pending a verified literature review; no novelty claim is made."),
    ]
    lim = pd.concat([lim, pd.DataFrame([dict(limitation_id=i, domain=d, limitation=t, source="Stage 7B synthesis") for i, d, t in new])],
                    ignore_index=True)
    return lim


def build_decision_matrix(K):
    rows = [
        ("G0 / G0m", "original spatial-detail references", "reference for fidelity; matched-support primary reference (G0m); fine-detail analyses",
         "as a compact representation", f"development 449: G0 {K['r_G0']['paired_accuracy_449']:.3f}, G0m {K['d_G0m']['acc']:.3f}; within signed agreement {K['r_G0m']['within_signed_agreement']:.3f}",
         f"benchmark 121: G0 {K['b_G0']['acc']:.3f}, G0m {K['b_G0m']['acc']:.3f}; fixed-threshold balanced accuracy {K['b_G0m']['bal']:.3f}",
         "boundary and low-baseline voxels carry disproportionate disagreement; lower agreement"),
        ("G4", "moderate smoothing", "moderate-scale analyses where more original detail is required",
         "as a high-agreement representation", f"within signed {K['r_G4']['within_signed_agreement']:.3f}; between-person variance retention {K['r_G4']['between_person_variance_retention']:.3f}; dev NI PASS",
         f"benchmark {K['b_G4']['acc']:.3f}", "intermediate trade-off; not in the confirmatory benchmark family"),
        ("G8 (= B)", "broad component / intermediate-broad smoothing", "broad-scale analyses; component decomposition",
         "-", f"within signed {K['r_G8']['within_signed_agreement']:.3f}; retention {K['r_G8']['between_person_variance_retention']:.3f}",
         f"benchmark {K['b_G8/B']['acc']:.3f}", "not in the confirmatory benchmark family"),
        ("G12", "broad, high-agreement native-grid representation", "analyses prioritizing agreement and broad spatial patterns on the native grid",
         "fine-detail analyses; claims of noninferiority to G0m in unseen participants",
         f"within signed {K['r_G12']['within_signed_agreement']:.3f}; retention {K['r_G12']['between_person_variance_retention']:.3f}; dev NI PASS (adj lower {K['d_G12']['lo']:+.4f})",
         f"benchmark {K['b_G12']['acc']:.3f}; G12−G0m NOT ESTABLISHED (adj lower {K['G12-G0m']['lo']:+.4f})",
         "~76% of between-person variance removed; agreement gains partly attenuation"),
        ("D8", "compact, strongly condition-informative representation", "compact storage/analysis of broad-scale condition information (14,812-sample grid)",
         "as an established noninferior replacement for G0m in unseen participants",
         f"dev NI PASS (adj lower {K['d_D8']['lo']:+.4f}); D8 = G12 at sampled coordinates",
         f"benchmark {K['b_D8']['acc']:.3f} (95% CI {ci3(K['b_D8']['lo'], K['b_D8']['hi'])}); D8−G0m and D8−G12 NOT ESTABLISHED",
         "inconclusive formal benchmark noninferiority; ~76% of between-person variance removed"),
        ("A4 (corrected)", "anatomically interpretable, strongly condition-informative representation", "region-level interpretation; compact 126-feature summaries",
         "claims of formal superiority over voxel representations",
         f"dev {K['c_A4']['acc']:.3f} (corrected); strong cross-site ordering; C3 (A5−A4) inconclusive",
         f"benchmark {K['b_A4']['acc']:.3f} (highest observed; 108/107: {K['sens'][('108', 'A4')].paired_ordering_accuracy:.3f}/{K['sens'][('107', 'A4')].paired_ordering_accuracy:.3f})",
         "atlas-orientation corrected; secondary comparisons descriptive only"),
        ("F (G0m − G4)", "complementary fine-scale investigation", "diagnostic study of fine-scale structure",
         "stand-alone representation", f"within signed {K['r_F']['within_signed_agreement']:.3f}; dev paired {K['r_F']['paired_accuracy_449']:.3f}",
         "not evaluated in the benchmark", "reproducible but less reliable; may contain non-neural structure"),
        ("M (G4 − G8)", "intermediate component", "component analyses only", "stand-alone representation",
         f"retention {K['r_M']['between_person_variance_retention']:.3f}", "not evaluated in the benchmark", "very low between-person variance"),
        ("clinical prediction", "no multiscale clinical candidate", "-", "claims that smoothing improves or harms psychopathology prediction",
         "nine retained clinical models; R² ≤ 0.053", "-", "not a controlled scale comparison"),
    ]
    return pd.DataFrame(rows, columns=["representation", "role", "recommended_uses", "not_recommended_for",
                                       "development_evidence", "benchmark_evidence", "principal_caveats"]).assign(
        status="task-dependent recommendation; no representation is universally optimal")


def build_deviations():
    rows = [
        ("DV01", "5A/5B", "2026-12", "correction", "Atlas-orientation defect: atlas.npy rows are C-order but Stage 5A/5B indexed them with Fortran-order indices (A2, A4, A6 strata, A8, 5B regional fidelity). Corrected by job 9894342; voxel PCA, Stage 5B noninferiority and G12/D8 selection unaffected; superseded values only in the correction table.", "conclusions unchanged (A4 0.886→0.940; C3 sign changed but remains inconclusive)", f"{COR}/authoritative_results_manifest.json"),
        ("DV02", "2B", "2026-12", "implementation fix", "Stage 2B initial analysis failed one check (weighted-rank bootstrap assumed no ties; 21 float32 ties). Tie-aware ranks and G0 full-mask coordinates for G0-reference contrasts recomputed in resume 9874000 without reprocessing.", "no representation, threshold or family changed", f"{S2B}/report.md §25"),
        ("DV03", "7A", "2026-12-11", "reporting", "Three Stage 7A anchor values differed from stated rounded values (G0m/F/M across-voxel agreement); reported, sources unchanged.", "none", f"{S7A}/anchor_verification.tsv"),
        ("DV04", "7A", "2026-12-11", "figure revision", "Stage 7A full runs 10111444 and 10111641 superseded by 10111715 only for figure-3 label placement (identical tables).", "none", "provenance_manifest.json"),
        ("DV05", "7 benchmark", "2026-12-12", "verification-code fix", "Smoke runs 10187200 and 10187532 failed one check each (label text containing 'PASS/FAIL'; same-second phase timestamps). Fixed with exact-cell checks and phase sequence numbers; scientific implementation unchanged; smoke 10187811 62/62.", "none (development pseudo-benchmark only)", "provenance_manifest.json"),
        ("DV06", "7 benchmark", "2026-12-12", "wording correction (Stage 7B)", "Locked benchmark_claims_registry.tsv states the sensitivity cohorts 'agree in direction with the primary contrasts'. Corrected wording: no sensitivity subset reverses the sign of the primary contrast estimates, although G12 versus G0m equals zero in the 107-person subset. The locked artifact is not overwritten.", "interpretation wording only", f"{BEN}/benchmark_claims_registry.tsv"),
        ("DV07", "seeds", "-", "documentation", "Bootstrap seeds: Stage 5B original 20266208; Stage 7A independent re-check 7202612 (difference of 1/449 in one bound explained by stream); locked benchmark 20268208.", "none", f"{BEN}/approved_methodology_freeze.json"),
        ("DV08", "3", "historical", "protocol limitation", "Normalization simulation S4 was excluded from oracle-bias verification after results were observed (historical; carried forward).", "historical exploratory only", "README.md (project)"),
        ("DV09", "2B", "2026-12", "deferral", "Chronological temporal subsets deferred (secondary; distributed alternating-block subsets primary).", "none", f"{S2B}/report.md §4"),
        ("DV10", "7 benchmark", "2026-12-12", "cohort hierarchy amendment", "After the independence audit, the 121 remained the sole primary cohort; the ISC-108 and strict-107 were added as descriptive overlapping sensitivity subsets (frozen before reserve access).", "no change to primary inference", f"{BEN}/approved_methodology_freeze.json"),
        ("DV11", "7 benchmark", "2026-12-11", "hyperparameter decision", "Fixed benchmark hyperparameters (voxel PCA k=64, C=10; A4 C=1) approved without new inner cross-validation; development fixed-k64/C10 OOF accuracies equal the nested values.", "none", f"{BEN}/development_benchmark_comparison.tsv"),
        ("DV12", "7B", "2026-12-12", "figure regeneration", "Stage 7A Figure 1 (stated the benchmark as PROPOSED) and Figure 2 (overlapping D6/D8 boxes) were regenerated as schematics in Stage 7B; all other figures are verified copies.", "none", "figure_inventory.tsv"),
        ("DV14", "7 benchmark", "2026-12-12", "bookkeeping (verified benign)", "Locked benchmark state.json differs from its completion.json checksum because the job sets state['phase_D'] = 'PASS' immediately after writing completion.json (same second). Removing only that flag reproduces the recorded SHA-256 exactly (4c9ff577…); Stage 7B verifies state.json by this reconstruction (marked * in the source registry). No locked result is affected.", "none", f"{BEN}/state.json"),
        ("DV13", "7B", "2026-12-12", "documentation", "Project README previously described the reserve as 'never accessed'; updated after Stage 7B to record the single locked evaluation (job 10188138).", "none", "README.md (project)"),
    ]
    return pd.DataFrame(rows, columns=["deviation_id", "stage", "date", "type", "description", "impact_on_conclusions", "source"])


# ---------------------------------------------------------------------------------------------------------------
# 4. figures
# ---------------------------------------------------------------------------------------------------------------
FIGS = [  # (fig_id, slot, caption, source rel path without extension, source job, source data)
    ("Fig1", "main", "Overall methodology and evidence tiers (regenerated schematic)", None, "7B", "schematic (no data)"),
    ("Fig2A", "main", "Spatial representation hierarchy (regenerated schematic)", None, "7B", "schematic (no data)"),
    ("Fig2B", "main", "Example participant maps across representations (existing illustration; not regenerated)", f"{S5B}/figures/fig6_examples", "9852405", f"{S5B} (existing figure)"),
    ("Fig3", "main", "Reliability versus amplitude and between-person variance retention (matched 389)", f"{S7A}/figures/fig3_central_tradeoff", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig3)"),
    ("Fig4", "main", "Original-image fidelity and spatial components F/M/B", f"{S7A}/figures/fig9_fidelity_components", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig9)"),
    ("Fig5", "main", "Corrected functional-condition information hierarchy (Stage 5A, 9894342)", f"{S7A}/figures/fig6_condition_hierarchy", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig6)"),
    ("Fig6", "main", "DEVELOPMENT multiscale discrimination and noninferiority (Bonferroni 9; nested CV, 449)", f"{S7A}/figures/fig5_noninferiority", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig5)"),
    ("Fig7", "main", "Development cross-site generalization and threshold portability (descriptive)", f"{S7A}/figures/fig7_cross_site", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig7)"),
    ("Fig8A", "main", "LOCKED BENCHMARK performance: development versus benchmark paired accuracy", f"{BEN}/figures/fig1_development_vs_benchmark", "10188138", f"{BEN}/figure_source_data.tsv.gz"),
    ("Fig8B", "main", "LOCKED BENCHMARK primary noninferiority (Bonferroni 3; all NOT ESTABLISHED)", f"{BEN}/figures/fig2_primary_noninferiority", "10188138", f"{BEN}/figure_source_data.tsv.gz"),
    ("Fig9A", "main", "Spatial compactness and filtering versus sampling (development)", f"{S7A}/figures/fig4_compactness", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig4)"),
    ("Fig9B", "main", "Spatial compactness versus benchmark discrimination", f"{BEN}/figures/fig3_compactness_vs_discrimination", "10188138", f"{BEN}/figure_source_data.tsv.gz"),
    ("FigS1A", "supplementary", "Boundary distance and disagreement (historical 60)", f"{S3D}/figures/05_boundary_distance_disagreement", "9335500", f"{S3D}"),
    ("FigS1B", "supplementary", "Reliability by normalization (historical 60)", f"{S3N}/figures/03_reliability_by_normalization", "9335501", f"{S3N}"),
    ("FigS1C", "supplementary", "Low-baseline amplitude effects (historical 60)", f"{S3N}/figures/07_low_baseline_amplitude", "9335501", f"{S3N}"),
    ("FigS1D", "supplementary", "Extreme-voxel energy and covariance contributions (historical 60)", f"{S3D}/figures/02_extreme_voxel_energy_covariance", "9335500", f"{S3D}"),
    ("FigS2", "supplementary", "Historical 60 versus confirmation 389 reliability", f"{S2B}/figures/fig6_historical_vs_confirmation", "9868863", f"{S2B}"),
    ("FigS3", "supplementary", "Retained clinical-model metrics (regenerated chart; not a controlled scale comparison)", None, "7B", f"{S7A}/clinical_utility_summary.tsv"),
    ("FigS4", "supplementary", "Atlas-orientation defect and correction", f"{COR}/figures/fig_atlas_orientation", "9894342", f"{COR}"),
    ("FigS5", "supplementary", "Benchmark: primary cohort versus overlapping descriptive subsets", f"{BEN}/figures/fig5_primary_vs_sensitivity_cohorts", "10188138", f"{BEN}/figure_source_data.tsv.gz"),
    ("FigS6", "supplementary", "Benchmark site-specific performance and fixed-threshold behaviour", f"{BEN}/figures/fig4_site_performance_thresholds", "10188138", f"{BEN}/figure_source_data.tsv.gz"),
    ("FigS7", "supplementary", "Individual-difference preservation (identification, variance retention)", f"{S7A}/figures/fig8_individual_differences", "10111715", f"{S7A}/figure_source_data.tsv.gz (fig8)"),
]


def box(ax, x, y, w, h, text, fc="#f4f4f4", fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec="#888888", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def arrow(ax, a, b, ls="-", c="#666666"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=c, ls=ls, lw=1.0))


def make_figures(V, T, K):
    fdir = DEST / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    src_rows, inv_rows, data_rows = [], [], []

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(fdir / f"{name}.{ext}", bbox_inches="tight", dpi=200 if ext == "png" else None)
        plt.close(fig)

    # Fig 1 methodology (regenerated)
    fig, ax = plt.subplots(figsize=(13, 5.6)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    top = [("Stage 1\nrepresentation audit\nhistorical 60\nPSC-SD maps reproduced\nbitwise (120/120)", "#f4f4f4"),
           ("Stages 2A, 3, 4\nhistorical 60\nreliability, normalization,\nboundary, spatial scale", "#f4f4f4"),
           ("Stage 2B (9868863/9874000)\nconfirmation 389\nsplit-half reliability,\nvariance, identification", "#eef5fd"),
           ("Stage 5A/5B\n(+ atlas fix 9894342)\ndevelopment 449, nested CV\nRest vs Movie; NI (Bonf. 9)", "#eef5fd"),
           ("Stage 6\n449 / 425\n9 retained clinical models\n(not refit)", "#eef5fd"),
           ("Stage 7A (10111715)\nresult-level integration\nproposed freeze", "#eef5fd")]
    w, gap = 0.148, 0.018
    for i, (t, fc) in enumerate(top):
        x = 0.005 + i * (w + gap)
        box(ax, x, 0.60, w, 0.30, t, fc=fc)
        if i:
            arrow(ax, (x - gap, 0.75), (x, 0.75))
    bot = [("Independence audit\n(10184263)\n14 of 121 pilot-exposed\n(11 representation, 3 QC)", "#fff4e6"),
           ("Approved freeze\n(sha 1063156b…)\nk=64, C=10; A4 C=1\nmargin 0.03, Bonf. 3", "#fff4e6"),
           ("Locked benchmark (10188138)\ntrain 449 → test 121\npredictions locked before scoring\n108 / 107 descriptive subsets", "#fde9dd"),
           ("Stage 7B synthesis\nno new computation\nclaims, limitations,\nmanuscript evidence", "#f4f4f4")]
    w2, gap2 = 0.19, 0.05
    for i, (t, fc) in enumerate(bot):
        x = 0.04 + i * (w2 + gap2)
        box(ax, x, 0.10, w2, 0.28, t, fc=fc)
        if i:
            arrow(ax, (x - gap2, 0.24), (x, 0.24))
    arrow(ax, (0.005 + 5 * (w + gap) + w / 2, 0.60), (0.20, 0.38), ls="--")
    ax.text(0.5, 0.02, "Six dimensions reported separately: temporal-subset agreement · original-image fidelity · functional-condition "
            "informativeness · individual-difference preservation · spatial compactness · clinical utility (no composite score)",
            ha="center", fontsize=7.5, color="#333333")
    ax.text(0.005, 0.95, "Development evidence (blue/grey)", fontsize=8, color="#333333")
    ax.text(0.98, 0.40, "Held-out evaluation within HBN (orange) — not external validation", fontsize=8, color="#333333", ha="right")
    ax.set_title("Methodology and evidence tiers", loc="left", fontsize=10)
    save(fig, "Fig1_methodology")
    data_rows += [dict(figure="Fig1", panel="schematic", item=t.replace("\n", " "), value=np.nan, source="schematic") for t, _ in top + bot]

    # Fig 2A hierarchy (regenerated; non-overlapping)
    fig, ax = plt.subplots(figsize=(12, 5)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, 0.01, 0.45, 0.11, 0.16, "G0\nproduction PSC-SD\nshared mask")
    box(ax, 0.16, 0.45, 0.11, 0.16, "G0m\ncommon support C")
    arrow(ax, (0.12, 0.53), (0.16, 0.53))
    gx = [("G2", 0.31), ("G4", 0.42), ("G6", 0.53), ("G8 = B", 0.64), ("G9", 0.75), ("G12", 0.86)]
    gw = 0.09
    for t, x in gx:
        box(ax, x, 0.66, gw, 0.11, t, fc="#e3effc")
    ax.text(0.31 + (0.86 + gw - 0.31) / 2, 0.81, "mask-aware Gaussian filtering (FWHM, mm); native 2-mm grid 91×109×91 = 902,629",
            ha="center", fontsize=8)
    arrow(ax, (0.27, 0.56), (0.31, 0.68))
    centre = {t: x + gw / 2 for t, x in gx}
    for t, src, lab in [("D4 (4 mm)\n46×55×46", "G6", "stride 2"), ("D6 (6 mm)\n31×37×31", "G9", "stride 3"),
                        ("D8 (8 mm)\n23×28×23\n= 14,812", "G12", "stride 4")]:
        cx = centre[src]
        box(ax, cx - 0.045, 0.34, 0.09, 0.15, t, fc="#fde9dd")
        arrow(ax, (cx, 0.66), (cx, 0.49), c="#f47230")
        ax.text(cx + 0.005, 0.575, lab, fontsize=6.5, color="#a0522d")
    box(ax, 0.16, 0.08, 0.11, 0.12, "F = G0m − G4", fc="#ddf5ef")
    box(ax, 0.30, 0.08, 0.11, 0.12, "M = G4 − G8", fc="#ddf5ef")
    ax.text(0.43, 0.13, "F + M + B = G0m exactly (components are not orthogonal frequency bands)", fontsize=8)
    box(ax, 0.01, 0.12, 0.11, 0.16, "A4\n63 Harvard–Oxford\nregions: mean, RMS\n(126 features)", fc="#ebe6fb")
    arrow(ax, (0.065, 0.45), (0.065, 0.28))
    ax.set_title("Spatial representation hierarchy (schematic; no images generated)", loc="left", fontsize=10)
    save(fig, "Fig2A_representation_hierarchy")
    data_rows += [dict(figure="Fig2A", panel="schematic", item=r, value=np.nan, source="representation_registry")
                  for r in ["G0", "G0m", "G2", "G4", "G6", "G8", "G9", "G12", "D4", "D6", "D8", "F", "M", "A4"]]

    # Fig S3 clinical (regenerated from verified table)
    cl = T["7a_clinical_utility_summary"].copy()
    cl["short"] = cl.title.str.split(" — ").str[0].str.slice(0, 40)
    cl = cl.sort_values(["target", "r2"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ycol = {"externalizing": "#f47230", "internalizing": "#257de0"}
    for i, r in enumerate(cl.itertuples(index=False)):
        ax.barh(i, r.r2, height=0.6, color=ycol[r.target], label=r.target if r.target not in ax.get_legend_handles_labels()[1] else None)
        ax.text(r.r2 + 0.001, i, f"{r.r2:.3f} (n={int(r.n)})", va="center", fontsize=7)
        data_rows.append(dict(figure="FigS3", panel="A", item=r.model_id, value=r.r2, source=f"{S7A}/clinical_utility_summary.tsv"))
    ax.set_yticks(range(len(cl))); ax.set_yticklabels(cl.short, fontsize=7)
    ax.set_xlabel("out-of-sample R² (development; retained models, not refit)")
    ax.set_xlim(0, max(cl.r2) * 1.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Retained clinical models: small R²; not a controlled comparison across spatial scales", loc="left", fontsize=9)
    save(fig, "FigS3_clinical_models")

    # copies of verified figures
    for fid, slot, cap, srcp, job, sdata in FIGS:
        names = {"Fig1": "Fig1_methodology", "Fig2A": "Fig2A_representation_hierarchy", "FigS3": "FigS3_clinical_models"}
        files = []
        if srcp is None:
            for ext in ("png", "pdf"):
                p = fdir / f"{names[fid]}.{ext}"
                files.append(p)
                src_rows.append(dict(figure_id=fid, file=rel(p), sha256=sha(p), origin="regenerated in Stage 7B",
                                     source_figure="-", source_figure_sha256="-", source_job="7B", source_data=sdata))
        else:
            for ext in ("png", "pdf"):
                s = resolve(srcp + "." + ext)
                if not s.exists():
                    continue
                dst = fdir / f"{fid}_{Path(srcp).name}.{ext}"
                shutil.copy2(s, dst)
                files.append(dst)
                src_rows.append(dict(figure_id=fid, file=rel(dst), sha256=sha(dst), origin="verified copy (unchanged bytes)",
                                     source_figure=rel(s), source_figure_sha256=sha(s), source_job=job, source_data=sdata))
        inv_rows.append(dict(figure_id=fid, slot=slot, caption=cap, files=";".join(p.name for p in files),
                             evidence_tier=("locked benchmark" if job == "10188138" else "development / historical" if job not in ("7B",) else "schematic / development"),
                             embedded_title_note=("embedded title carries Stage 7A numbering; caption here supersedes" if "integrated_development" in (srcp or "") else ""),
                             source_job=job))
    write_tsv(pd.DataFrame(data_rows), "figures/figure_source_data_stage7b.tsv")
    src_rows.append(dict(figure_id="(source data)", file=rel(fdir / "figure_source_data_stage7b.tsv"),
                         sha256=sha(fdir / "figure_source_data_stage7b.tsv"), origin="Stage 7B", source_figure="-",
                         source_figure_sha256="-", source_job="7B", source_data="regenerated figures"))
    return pd.DataFrame(inv_rows), pd.DataFrame(src_rows)


# ---------------------------------------------------------------------------------------------------------------
# 5. manuscript tables
# ---------------------------------------------------------------------------------------------------------------
def manuscript_tables(V, T, K, cohorts, rsum, bsum, lim):
    tabs = []

    def put(tid, name, df, sources, note=""):
        write_tsv(df, f"tables/{tid}_{name}.tsv")
        tabs.append(dict(table_id=tid, name=name, file=f"tables/{tid}_{name}.tsv", rows=len(df), sources=sources,
                         rounding="accuracies 3 dp; differences/bounds 4 dp; computed from full precision", note=note))
        return df

    put("T01", "cohort_accounting", cohorts[["cohort", "n", "RU", "CBIC", "CUNY", "role", "evidence_tier", "overlap"]],
        f"{S7A}/cohort_accounting.tsv; {BEN}/sensitivity_cohort_membership.tsv; {BEN}/final_model_registry.json")
    pol = V["policy"]
    proc = pd.DataFrame([
        ("input", "fMRIPrep preprocessed BOLD, MNI152NLin6Asym 2 mm; Rest and Movie (one run each)", "policy input_suffixes"),
        ("temporal window", f"frames {pol['selected_window']['start_index_inclusive']}–{pol['selected_window']['stop_index_exclusive'] - 1} ({pol['selected_window']['expected_frames']} frames, TR {pol['selected_window']['tr_seconds']} s, {pol['selected_window']['duration_seconds']} s)", "selected_window"),
        ("motion censoring", f"FD > {pol['motion_detection']['fd_threshold_mm']} mm (no neighbour expansion) plus in-window non-steady-state outliers; std DVARS diagnostic only", "motion_detection"),
        ("condition eligibility", f"≤ {pol['condition_eligibility']['maximum_contaminated_fraction']:.0%} contaminated; ≥ {pol['condition_eligibility']['minimum_usable_frames']} usable frames; residual df ≥ {pol['condition_eligibility']['minimum_effective_residual_df']}; span ≥ {pol['condition_eligibility']['minimum_retained_span_fraction']:.0%}; ≤ {pol['condition_eligibility']['maximum_consecutive_contaminated_frames']} consecutive contaminated", "condition_eligibility"),
        ("normalization", "voxel baseline = mean raw BOLD over retained frames; PSC = 100(x/m − 1)", "nuisance_model / Stage 1 audit"),
        ("nuisance regression", "intercept, linear trend, 6 motion + derivatives + squares (24), 5 aCompCor; fit on usable rows; no temporal filter; rank-adjusted", "nuisance_model"),
        ("variability estimator", "SD = sqrt(RSS / (n_usable − rank))", "variability_estimator"),
        ("shared mask", f"anatomical intersection ∩ mean BOLD ≥ {pol['spatial_mask']['minimum_mean_bold_fraction_of_positive_median']:.0%} of positive median ∩ zero occupancy ≤ {pol['spatial_mask']['maximum_zero_occupancy_fraction_each_condition']:.0%} (both conditions)", "spatial_mask"),
        ("geometry", "91×109×91, 2 mm isotropic; affines identical within participant", "Stage 1 geometry verification"),
        ("common support C", "shared mask ∩ Gaussian kernel mass ≥ 0.5 at all scales (Stage 5B)", "Stage 5B"),
        ("temporal subsets (2B)", "alternating 12-frame blocks; matched retained-frame count; subset-specific PSC-SD", "Stage 2B report §4"),
        ("policy file", f"sha256 {EXPECT['POLICY'][:12]}…; internal label '{pol['status']}'", "metadata/preprocessing_motion_policy_v02.json"),
    ], columns=["step", "specification", "source_field"])
    put("T02", "image_processing", proc, "metadata/preprocessing_motion_policy_v02.json; Stage 1 report; Stage 2B report")
    put("T03", "representation_definitions", T["7a_representation_registry"][["representation", "family", "definition", "support", "grid_shape"]],
        f"{S7A}/representation_registry.tsv")
    r = rsum.set_index("representation").loc[["G0", "G0m", "G4", "G8", "G12", "D8", "F", "M"]].reset_index()
    t4 = r[["representation", "within_signed_agreement", "across_voxel_signed_agreement", "regional_signed_agreement",
            "signed_rms_retention", "between_person_variance_retention", "normalized_disagreement",
            "opposite_subset_fidelity", "disagreement_variance_ratio_median", "disagreement_variance_ratio_total"]].round(3)
    put("T04", "reliability_and_fidelity_389", t4, f"{S7A}/integrated_representation_summary.tsv; {S7A}/reliability_fidelity_tradeoffs.tsv")
    cis = T["7a_condition_information_summary"]
    t5 = cis[["table", "item", "label", "paired_accuracy", "ci95_low", "ci95_high", "auroc", "balanced_accuracy", "adj_ci_low", "adj_ci_high", "status"]].copy()
    for c in ["paired_accuracy", "ci95_low", "ci95_high", "auroc", "balanced_accuracy", "adj_ci_low", "adj_ci_high"]:
        t5[c] = t5[c].round(3)
    put("T05", "corrected_condition_information", t5, f"{S7A}/condition_information_summary.tsv (from {COR})")
    ni = T["s5b_ni"][["contrast_id", "processed", "processed_paired_accuracy", "difference", "adjusted_one_sided_lower", "noninferiority"]].copy()
    ni["family"] = "development primary NI vs G0m (Bonferroni 9)"
    fs = T["s5b_fs"][["downsampled", "matched_gaussian", "difference", "adjusted_one_sided_lower", "noninferiority_vs_prefilter"]].copy()
    fs.columns = ["processed", "reference", "difference", "adjusted_one_sided_lower", "noninferiority"]
    fs["family"] = "development filtering vs sampling (Bonferroni 3)"
    t6 = pd.concat([ni.rename(columns={"processed_paired_accuracy": "paired_accuracy"}), fs], ignore_index=True)
    t6[["paired_accuracy"]] = t6[["paired_accuracy"]].round(3)
    t6[["difference", "adjusted_one_sided_lower"]] = t6[["difference", "adjusted_one_sided_lower"]].round(4)
    put("T06", "multiscale_development", t6, f"{S5B}/primary_noninferiority.tsv; {S5B}/filtering_vs_sampling_contrasts.tsv")
    put("T07", "spatial_compactness", T["b_spatial_compactness_summary"][["representation", "grid", "full_grid_samples",
        "full_grid_reduction_vs_native", "benchmark_valid_samples_median", "valid_support_reduction_vs_G0_median",
        "model_input_features", "classifier_dimensionality", "raw_float32_bytes_per_image_median"]].round(3),
        f"{BEN}/spatial_compactness_summary.tsv", "spatial samples ≠ file size ≠ classifier dimensionality")
    xs = T["7a_cross_site_generalization_summary"][["representation", "scheme", "n_test", "paired_accuracy",
                                                    "difference_vs_G0m", "balanced_accuracy_fixed_threshold", "auroc", "flags"]].copy()
    xs["evidence"] = "development cross-site (descriptive)"
    put("T08", "cross_site", xs.round(3), f"{S7A}/cross_site_generalization_summary.tsv",
        "benchmark site-specific values are in T12 source / FigS6")
    t9 = rsum.set_index("representation").loc[["G0", "G0m", "G4", "G8", "G12", "D8", "F", "M"]].reset_index()[
        ["representation", "identification_accuracy", "between_person_variance_retention", "between_variance_reduction_fold"]].round(3)
    put("T09", "individual_differences", t9, f"{S7A}/integrated_representation_summary.tsv; {S7A}/reliability_fidelity_tradeoffs.tsv")
    p = V["bperf"].reset_index()[["representation", "n_participants", "paired_ordering_accuracy", "paired_accuracy_ci95_low",
                                  "paired_accuracy_ci95_high", "auroc", "balanced_accuracy", "ranking_loss"]].round(3)
    put("T10", "benchmark_performance", p, f"{BEN}/benchmark_performance_summary.tsv")
    n = V["bni"].reset_index()[["contrast", "processed_paired_accuracy", "reference_paired_accuracy", "difference",
                               "ci95_two_sided_low", "ci95_two_sided_high", "bonferroni3_one_sided_lower",
                               "bonferroni3_one_sided_upper_companion", "discordant_participants", "processed_better",
                               "reference_better", "decision"]]
    n = n.assign(**{c: n[c].round(4) for c in ["processed_paired_accuracy", "reference_paired_accuracy", "difference",
                                               "ci95_two_sided_low", "ci95_two_sided_high", "bonferroni3_one_sided_lower",
                                               "bonferroni3_one_sided_upper_companion"]})
    put("T11", "benchmark_primary_noninferiority", n, f"{BEN}/primary_noninferiority.tsv",
        "95% intervals nominal two-sided; only the Bonferroni-3 one-sided bounds are adjusted")
    sc = T["b_sensitivity_cohort_comparison"][["cohort", "quantity", "n", "estimate", "ci95_low", "ci95_high", "minus_primary_121"]].round(4)
    sc["status"] = np.where(sc.cohort == "primary_121", "primary cohort (decisions in T11)", "descriptive overlapping subset; no PASS/FAIL")
    put("T12", "sensitivity_cohorts", sc, f"{BEN}/sensitivity_cohort_comparison.tsv")
    cl = T["7a_clinical_utility_summary"][["model_id", "target", "cohort", "n", "r2", "mse", "mae", "status", "demographic_adjustment"]].copy()
    cl[["r2", "mse", "mae"]] = cl[["r2", "mse", "mae"]].round(4)
    put("T13", "clinical_information", cl, f"{S7A}/clinical_utility_summary.tsv (from stage_6_clinical_information/results)")
    put("T14", "limitations", lim[["limitation_id", "domain", "limitation"]], "final_limitations_registry.tsv")
    return pd.DataFrame(tabs)


# ---------------------------------------------------------------------------------------------------------------
# 6. manuscript evidence package (text)
# ---------------------------------------------------------------------------------------------------------------
def texts(V, T, K):
    M = V["membership"]
    pol = V["policy"]
    g12, d8, g0m = K["r_G12"], K["r_D8"], K["r_G0m"]
    t12, t8 = K["t_G12"], K["t_D8"]
    bD8, bG12, bG0m, bA4 = K["b_D8"], K["b_G12"], K["b_G0m"], K["b_A4"]
    s = K["sens"]
    dv = K["devbench"]
    acc_range = (min(K["b_" + r]["acc"] for r in V["bperf"].index), max(K["b_" + r]["acc"] for r in V["bperf"].index))
    PAdef = ("Paired ordering accuracy is computed per participant: the fitted classifier scores the participant's own Rest "
             "and Movie images, and the participant receives 1 if the Movie image has the higher Movie logit, 0.5 for an "
             "exact tie and 0 otherwise; the cohort value is the mean over participants. It measures within-participant "
             "ordering and is not ordinary standalone image classification, which thresholds each image independently "
             "(fixed-threshold balanced accuracy, sensitivity and specificity are reported separately).")
    s2a = V["s2a"]["primary"]
    s3n = V["s3n"]["evidence"]
    cmp = {c: K[c] for c in ORIENT}
    xs = K["xs"]

    def xsv(rep, sch):
        x = xs[(xs.representation == rep) & (xs.scheme == sch)]
        return float(x.paired_accuracy.iloc[0])

    methods = f"""# Manuscript methods (evidence package; Stage 7B)

Working title: *Beyond Reliability: Multiscale Information Preservation in Functional Brain Images*
(alternative: *Beyond Reliability: Trade-offs Between Spatial Fidelity, Functional Informativeness, and Individual Differences in fMRI Variability Maps*).

All values below are taken from verified authoritative outputs (see `final_authoritative_source_registry.tsv`). Citations
are deliberately absent; `literature_review_requirements.md` lists the statements that require them.

## M1. Data and cohorts
Healthy Brain Network (HBN) fMRIPrep derivatives, Rest and Movie runs. Cohorts (Table T01):
- historical methodological cohort, n = 60 (RU 30, CBIC 30): Stages 1–4 exploratory work, computationally reproduced;
- development cohort, n = 449 (RU 266, CBIC 183): all model selection (nested cross-validation, folds frozen before Stage 5A) and final-model training;
- nonoverlapping reliability-confirmation cohort, n = 389 (= 449 minus the 60; RU 236, CBIC 153): Stage 2B; part of the development cohort, not untouched;
- emotion-aware clinical cohort, n = 425 (subset of the 449): Stage 6 retained clinical models;
- benchmark reserve, n = 121 (RU {M['sites121'].get('HBNsiteRU', 0)}, CBIC {M['sites121'].get('HBNsiteCBIC', 0)}, CUNY {M['sites121'].get('HBNsiteCUNY', 0)}): sole primary inferential benchmark cohort, no overlap with the 449;
- descriptive sensitivity subsets of the 121: ISC-admitted 108 and the 107 participants with no identified prior methodological pilot exposure (107∩108 = {M['n107_108']}).

## M2. From 4D recordings to compact PSC-SD maps
For each participant and condition the frozen production policy (`metadata/preprocessing_motion_policy_v02.json`,
sha256 {EXPECT['POLICY'][:12]}…, pinned by the production implementation) was applied:
1. temporal window: frames {pol['selected_window']['start_index_inclusive']}–{pol['selected_window']['stop_index_exclusive'] - 1} ({pol['selected_window']['expected_frames']} frames; TR {pol['selected_window']['tr_seconds']} s; {pol['selected_window']['duration_seconds']} s);
2. motion censoring: frames with framewise displacement > {pol['motion_detection']['fd_threshold_mm']} mm and in-window non-steady-state outliers were removed (no neighbouring-frame expansion; standardized DVARS recorded as a diagnostic only); conditions required ≤ {pol['condition_eligibility']['maximum_contaminated_fraction']:.0%} contaminated frames, ≥ {pol['condition_eligibility']['minimum_usable_frames']} usable frames, residual df ≥ {pol['condition_eligibility']['minimum_effective_residual_df']}, retained span ≥ {pol['condition_eligibility']['minimum_retained_span_fraction']:.0%}, ≥ {pol['condition_eligibility']['minimum_retained_fraction_per_partition']:.0%} retained per quarter and ≤ {pol['condition_eligibility']['maximum_consecutive_contaminated_frames']} consecutive contaminated frames;
3. signal normalization: voxel baseline m = mean raw BOLD over retained frames; percent signal change PSC = 100(x/m − 1);
4. nuisance regression on retained rows: intercept, linear trend, six motion parameters with derivatives and squares (24 terms) and five aCompCor components; no temporal filtering; rank-adjusted design;
5. variability estimate: residual standard deviation SD = sqrt(RSS/(n − rank)) in PSC units;
6. shared spatial support: intersection of anatomical masks ∩ mean BOLD ≥ {pol['spatial_mask']['minimum_mean_bold_fraction_of_positive_median']:.0%} of the positive median in both conditions ∩ zero occupancy ≤ {pol['spatial_mask']['maximum_zero_occupancy_fraction_each_condition']:.0%};
7. production geometry: 91 × 109 × 91 voxels, 2 mm isotropic (902,629 grid positions).
Technical QC (Stage 1, 60 participants): all 120 production maps were reproduced bitwise from the 4D data (maximum absolute
error 0); retained frames median 240 (198–247); nuisance rank median 31; residual df median 209 (minimum 167). The policy file
retains an internal status label "{pol['status']}" although its hash is pinned by the production code (limitation L26).

## M3. Representations (Table T03; Fig. 2)
G0 is the production map on the full shared mask; G0m restricts G0 to the common support C (shared mask ∩ Gaussian kernel
mass ≥ 0.5 at every scale). G2–G12 apply mask-normalized (mask-aware) Gaussian filtering with the stated FWHM on C on the
native grid. D4, D6 and D8 sample the matched prefiltered images G6, G9 and G12 at strides 2, 3 and 4 (4-, 6- and 8-mm
lattices; D8 = 23 × 28 × 23 = {K['d8_grid']:,} positions). F = G0m − G4, M = G4 − G8 and B = G8 satisfy F + M + B = G0m
exactly; they are not orthogonal frequency bands. A4 summarises 63 Harvard–Oxford regions by regional mean and RMS (126
features) using the corrected C-order atlas indexing (job 9894342).

Spatial-sample reduction, valid-support reduction, classifier input dimensionality and file size are distinct quantities:
D8 reduces the full grid {K['d8_red']:.2f}-fold ({K['native_grid']:,} → {K['d8_grid']:,}) and the median valid support
≈{K['d8_valid_red']:.0f}-fold relative to G0; every voxel classifier uses 64 PCA scores; A4 uses 126 features.

## M4. Temporal-subset agreement (Stage 2A historical; Stage 2B confirmation)
Within each recording, retained frames were split into alternating 12-frame blocks (distributed subsets), thinned to a
matched retained-frame count and processed into subset-specific PSC-SD maps with independent nuisance designs. Agreement was
quantified within participants (Spearman between subsets), across participants per voxel, and regionally. Between-person
variance (var((A+B)/2)) and disagreement (error) variance (var(A−B)/2) were computed per coordinate. Centered RMS retention,
opposite-subset fidelity and within-site identification were computed relative to G0m. This is within-session split-half
agreement, not test–retest reliability across sessions.

## M5. Functional-condition information (Stage 5A corrected; Stage 5B)
Rest-versus-Movie discrimination used nested 5-fold cross-validation in the 449 with frozen folds; training-only
preprocessing (coverage filtering, imputation, PCA, standardization); L2 logistic regression. {PAdef}
Controls: theoretical chance (A0), technical/recording quality (A1), mask negative control (A2), global intensity
statistics (A3a/A3b), technical + nonspatial intensity (A7), within-stratum spatially shuffled voxel PCA (A6; strata = 63
atlas regions plus one outside-atlas stratum), and 4D reference representations ReHo (A10a) and seed connectivity (A10b).
Incremental contrasts C1–C6 used Bonferroni adjustment. Cross-site transfer trained on one site and tested on the other
(descriptive). Stage 5B primary noninferiority compared nine processed representations with G0m (margin 0.03; one-sided
Bonferroni over 9; 20,000 site-stratified bootstrap replicates; seed 20266208); G12 (largest passing FWHM) and D8 (coarsest
passing downsampled representation) were selected mechanically. Filtering-versus-sampling contrasts (D4−G6, D6−G9, D8−G12)
and a full-mask G0-reference sensitivity analysis were secondary.

## M6. Clinical information (Stage 6)
Nine previously established clinical prediction models (externalizing/internalizing; n = 449 or 425) were retained and
reported from their saved metrics; none was refit and no outcome values or predictions were read in Stages 6–7. They do not
form a controlled comparison across the G0/G4/G8/G12/D8 family.

## M7. Locked held-out participant evaluation
Independence audit (job 10184263) before execution: 62,165 files scanned; no reserve participant appeared in any predictive
model training or predictive evaluation; {V['exposure']['n_pilot_processed']} of the 121 had been processed in pre-split
methodological pilots ({V['exposure']['representation_pilot']} in the non-predictive Stage 3 representation pilot,
{V['exposure']['preprocessing_pilot']} in preprocessing/QC pilots). The approved methodology freeze
(`approved_methodology_freeze.json`, sha256 {EXPECT['BEN_FREEZE'][:12]}…) was written and checksummed before any reserve image
was read; it fixed the training cohort (449), the cohort hierarchy (121 primary; 108 and 107 descriptive), the seven
representations (G0, G0m, G4, G8, G12, D8, A4), hyperparameters (voxel PCA k = 64 and C = 10; A4 C = 1; no inner
cross-validation), the fixed decision threshold (logit 0), the margin (0.03), the three-comparison family (D8−G0m,
G12−G0m, D8−G12; one-sided Bonferroni, adjusted quantile 0.05/3), 20,000 site-stratified participant bootstrap replicates
(seed 20268208) and the strict decision rule (noninferiority established only if the adjusted lower bound > −0.03). Exactly
seven models were fitted once on the 449 and checksummed; reserve predictions were written and checksummed before scoring
(phase order verified by sequence numbers). Ties received half credit. Sensitivity subsets reused the same predictions and
received no PASS/FAIL decisions.

## M8. Statistical reporting
Evidence tiers are kept separate: historical exploratory (60), nonoverlapping reliability confirmation (389, within
development), development cross-validation (449), final development-trained benchmark models, primary held-out inference
(121) and descriptive sensitivity analyses (108, 107). Development and benchmark predictions are never pooled. Stage 7B
introduced no new statistical tests; derived ratios (fold changes) are descriptive. Nominal 95% intervals are not
multiplicity-adjusted.
"""

    results = f"""# Manuscript results (evidence package; Stage 7B)

Values are full-precision source values rounded for presentation (accuracies 3 dp; differences and bounds 4 dp).
Development and benchmark findings are reported separately throughout.

## R1. Representation validity (Part I)
Production PSC-SD maps were reproduced bitwise (120/120 maps; maximum absolute error 0) in the 60-person methodological
cohort; median retained frames 240 (198–247) and residual df 209 (minimum 167). In Stage 2B all 389 confirmation
participants yielded valid Rest and Movie subsets (0 exclusions).

## R2. Reliability and normalization (Part II; historical 60 and confirmation 389)
Condition-specific maps were highly stable within participants (389: Rest {K['r_G0m']['within_rest_agreement']:.3f}, Movie
{K['r_G0m']['within_movie_agreement']:.3f} for G0m), whereas signed Movie-minus-Rest maps were much less stable
(within-participant signed agreement {g0m['within_signed_agreement']:.3f}; across-participant voxel agreement
{g0m['across_voxel_signed_agreement']:.3f}). One explanation consistent with these data: subtracting two highly correlated condition maps
removes their shared spatial structure, leaving a smaller signal in which subset disagreement is relatively larger. In the historical cohort,
regional signed-change reliability was high (median {s2a['median_signed_spearman']:.3f}; Stage 2A decision Category
{V['s2a']['category']}) and no smoothing level met all screening criteria. Boundary-shell and low-baseline voxels contributed
disproportionate disagreement (G0m median disagreement 3.57 and 3.14 versus 0.27 in the interior; Stage 4 consolidation),
the top 1% of voxels accounted for 0.704 of the extreme-value influence measure, and normalization choice mattered
(Stage 3 normalization outcome C; production fraction of voxels with baseline < 10% of the positive median
{s3n['production_frac_below_10pct_median']:.4f}). Historical and confirmation cohorts agreed in the direction of these
effects descriptively (Fig. S2).

## R3. Spatial information preservation (Part III; Fig. 3, Fig. 4; Table T04)
On the matched 389, filtering increased agreement and reduced amplitude and between-person variance:

{md_table(pd.DataFrame([dict(representation=r, within_signed=K['r_' + r]['within_signed_agreement'], across_voxel_signed=K['r_' + r]['across_voxel_signed_agreement'], centered_rms_retention=K['r_' + r]['signed_rms_retention'], between_person_variance_retention=K['r_' + r]['between_person_variance_retention'], opposite_subset_fidelity=K['r_' + r]['opposite_subset_fidelity'], regional_signed=K['r_' + r]['regional_signed_agreement']) for r in ['G0m', 'G4', 'G8', 'G12', 'D8', 'F', 'M']]))}

G12 and D8 achieved substantially higher agreement than G0m (within-participant {g12['within_signed_agreement']:.3f} and
{d8['within_signed_agreement']:.3f} versus {g0m['within_signed_agreement']:.3f}) while retaining approximately
{100 * g12['between_person_variance_retention']:.0f}% of the original between-person variance
({g12['between_person_variance_retention']:.4f} and {d8['between_person_variance_retention']:.4f}). For G12 the disagreement
variance fell approximately {t12['error_variance_reduction_fold_median']:.0f}-fold by median per-coordinate ratio
({t12['error_variance_ratio_median']:.4f}) and approximately {t12['error_variance_reduction_fold_total']:.0f}-fold using total
variances ({t12['error_variance_ratio_total']:.4f}), whereas between-person variance fell approximately
{t12['between_variance_reduction_fold']:.1f}-fold. These ratios are different descriptive quantities and are not
interchangeable. Opposite-subset fidelity fell from {g0m['opposite_subset_fidelity']:.3f} (G0m) to
{g12['opposite_subset_fidelity']:.3f} (G12). The fine component F remained comparatively faithful to the original
(opposite-subset fidelity {K['r_F']['opposite_subset_fidelity']:.3f}) but less reliable ({K['r_F']['within_signed_agreement']:.3f}).
Fidelity is measured against G0m, which is itself noisy, and is not biological ground truth.

## R4. Functional-condition information (Part IV; corrected Stage 5A; Fig. 5; Table T05)
Development nested cross-validation (449): technical features A1 {K['c_A1']['acc']:.3f}; global intensity A3b
{K['c_A3b']['acc']:.3f}; mask control A2 {K['c_A2']['acc']:.3f}; voxel PCA A5 {K['c_A5']['acc']:.3f}; corrected anatomical
A4 {K['c_A4']['acc']:.3f} (95% CI {ci3(K['c_A4']['lo'], K['c_A4']['hi'])}; permutation p = {V['perm_p']:.3f}, 200
permutations); A8 {K['c_A8']['acc']:.3f}; within-stratum shuffled A6 {K['c_A6s1']['acc']:.3f}–{K['c_A6s3']['acc']:.3f}; 4D
reference representations ReHo {K['c_A10a']['acc']:.3f} and seed connectivity {K['c_A10b']['acc']:.3f}. C3 (A5 − A4)
{K['C3']['diff']:+.4f} (adjusted {K['C3']['lo']:.4f} to {K['C3']['hi']:.4f}) is inconclusive. Development cross-site transfer
of A4 was strong in both directions (RU→CBIC {xsv('A4 (corrected 5A)', 'RU_to_CBIC'):.3f}; CBIC→RU {xsv('A4 (corrected 5A)', 'CBIC_to_RU'):.3f});
fixed-threshold portability was limited.

## R5. Multiscale filtering and sampling (Part V; development; Fig. 6; Table T06)
In development nested cross-validation (449) all nine processed representations were noninferior to G0m (Bonferroni 9;
G12 {K['d_G12']['acc']:.4f} and D8 {K['d_D8']['acc']:.4f} versus G0m {K['d_G0m']['acc']:.4f}; adjusted lower bounds
{K['d_G12']['lo']:+.4f} and {K['d_D8']['lo']:+.4f}). Filtering versus sampling: D4−G6 {K['fs_D4']['diff']:+.4f}
({K['fs_D4']['dec']}), D6−G9 {K['fs_D6']['diff']:+.4f} (adjusted lower {K['fs_D6']['lo']:+.4f}; not established — the D6-versus-G9
exception), D8−G12 {K['fs_D8']['diff']:+.4f} ({K['fs_D8']['dec']}). D8 equals G12 exactly at sampled coordinates, so D8/G12
agreement there is not independent evidence. The full-mask G0-reference sensitivity analysis gave the same classifications
(secondary).

## R6. Clinical information (Part VI; Table T13; Fig. S3)
The nine retained clinical models had small out-of-sample R² (range {T['7a_clinical_utility_summary'].r2.min():.4f}–{T['7a_clinical_utility_summary'].r2.max():.4f}).
Strong Rest/Movie discrimination therefore did not translate into strong psychopathology prediction in these models; because
they were not a controlled comparison across the representation family, no causal statement about smoothing is made.

## R7. Locked held-out participant evaluation (Part VII; Fig. 8, Fig. 9B, Fig. S5–S6; Tables T10–T12)
All 121 reserve participants were eligible (RU {M['sites121'].get('HBNsiteRU', 0)}, CBIC {M['sites121'].get('HBNsiteCBIC', 0)},
CUNY {M['sites121'].get('HBNsiteCUNY', 0)}; 0 exclusions). Benchmark paired ordering accuracy ranged from {acc_range[0]:.3f} to
{acc_range[1]:.3f}:

{md_table(V['bperf'].reset_index()[['representation', 'paired_ordering_accuracy', 'paired_accuracy_ci95_low', 'paired_accuracy_ci95_high', 'auroc', 'balanced_accuracy']].rename(columns={'paired_ordering_accuracy': 'paired_accuracy', 'paired_accuracy_ci95_low': 'ci95_low', 'paired_accuracy_ci95_high': 'ci95_high'}))}

Primary noninferiority (margin 0.03; one-sided Bonferroni over 3; 20,000 site-stratified replicates):

| comparison | difference | nominal 95% CI | adjusted lower bound | discordant (processed better / reference better) | decision |
|---|---|---|---|---|---|
""" + "\n".join(
        f"| {c} | {cmp[c]['diff']:+.4f} | {cmp[c]['cil']:+.4f} to {cmp[c]['cih']:+.4f} | {cmp[c]['lo']:+.4f} | {cmp[c]['disc']} ({cmp[c]['pb']} / {cmp[c]['rb']}) | {cmp[c]['dec']} |"
        for c in ORIENT) + f"""

All three prespecified noninferiority claims were NOT ESTABLISHED. The benchmark establishes strong held-out condition
discrimination for every representation, including D8 (paired accuracy {bD8['acc']:.4f}, 95% CI {ci3(bD8['lo'], bD8['hi'])},
with {K['d8_grid']:,} full-grid samples versus {K['native_grid']:,}, ≈{K['d8_red']:.2f}-fold full-grid and
≈{K['d8_valid_red']:.0f}-fold valid-support reduction relative to G0), but it does not establish the prespecified
noninferiority claims. Inferiority was not shown either: the adjusted upper companion bounds ({cmp['D8-G0m']['up']:+.4f},
{cmp['G12-G0m']['up']:+.4f}, {cmp['D8-G12']['up']:+.4f}) all exceed −0.03. The nominal 95% intervals are not
multiplicity-adjusted.

Precision was limited: only {cmp['D8-G0m']['disc']}, {cmp['G12-G0m']['disc']} and {cmp['D8-G12']['disc']} participants were
discordant for the three comparisons. One full-credit participant changing from incorrect to correct changes the mean paired
accuracy by 1/121 ≈ 0.0083 (a tie changes it by half that); this is a granularity statement, not a minimum detectable effect.
The inconclusive results are not attributable to sample size alone: the observed contrasts also differed from their
development estimates (D8−G0m {K['d_D8']['diff']:+.4f} → {cmp['D8-G0m']['diff']:+.4f}; G12−G0m {K['d_G12']['diff']:+.4f} →
{cmp['G12-G0m']['diff']:+.4f}; D8−G12 {K['fs_D8']['diff']:+.4f} → {cmp['D8-G12']['diff']:+.4f}), with G0m higher
({K['d_G0m']['acc']:.3f} → {bG0m['acc']:.3f}) and D8 lower ({K['d_D8']['acc']:.3f} → {bD8['acc']:.3f}) than in development.
A larger sample would not necessarily establish noninferiority.

Corrected A4 had the highest observed benchmark accuracy ({bA4['acc']:.4f}, 95% CI {ci3(bA4['lo'], bA4['hi'])}; development
{K['c_A4']['acc']:.3f}; 108 subset {s[('108', 'A4')].paired_ordering_accuracy:.3f}; 107 subset {s[('107', 'A4')].paired_ordering_accuracy:.3f}).
Secondary nominal comparisons (A4−G0, A4−D8, A4−G12) are descriptive, were not part of the confirmatory family, and do not
establish formal superiority.

Sensitivity subsets (descriptive; same predictions; overlapping participants; not independent replications): ISC-108
D8−G0m {s[('108', 'D8-G0m')].difference:+.4f}, G12−G0m {s[('108', 'G12-G0m')].difference:+.4f}, D8−G12 {s[('108', 'D8-G12')].difference:+.4f};
strict-107 D8−G0m {s[('107', 'D8-G0m')].difference:+.4f}, G12−G0m {s[('107', 'G12-G0m')].difference:+.4f}, D8−G12
{s[('107', 'D8-G12')].difference:+.4f}. No sensitivity subset reverses the sign of the primary contrast estimates, although
G12 versus G0m equals zero in the 107-person subset. Neither subset can override the primary inference.

Sites: RU (n = 67) and CBIC (n = 50) paired accuracies are in Fig. S6; the CUNY site (n = 4; 2 in the 107) was absent from
training and its results are anecdotal; no claim of unseen-site generalization is made. At the fixed logit-0 threshold,
G0/G0m labelled 31–36% of Rest images as Movie versus ≈19–20% for G8, G12, D8 and A4, so fixed-threshold metrics (balanced
accuracy G0m {bG0m['bal']:.3f}, D8 {bD8['bal']:.3f}, A4 {bA4['bal']:.3f}) are less portable than paired ordering.
"""

    discussion = f"""# Manuscript discussion outline (PROVISIONAL — pending verified literature review)

1. **Reliability is not sufficient.** Filtering increased split-half agreement strongly (G12 within-participant
   {g12['within_signed_agreement']:.3f} vs G0m {g0m['within_signed_agreement']:.3f}) while removing ≈76% of between-person
   variance and most original-image amplitude. Agreement gains therefore partly reflect attenuation and induced spatial
   autocorrelation. [literature: reliability–validity trade-offs; smoothing and autocorrelation]
2. **Condition information survives broad smoothing and compact sampling.** Development analyses and the locked benchmark
   both show strong Rest/Movie paired ordering for G12 and D8 ({bG12['acc']:.3f}, {bD8['acc']:.3f} held-out). [literature:
   naturalistic viewing vs rest; BOLD variability]
3. **Formal noninferiority remains uncertain.** None of the three locked comparisons established noninferiority; the
   observed contrasts moved toward or below zero relative to development; selection-conditional development estimates may be
   optimistic. Discuss precision (few discordant participants) without attributing the result to sample size alone.
   [literature: noninferiority design; winner's curse / selection-conditional estimates; held-out evaluation]
4. **Anatomical summaries are strong and interpretable.** Corrected A4 performed best descriptively in development and the
   benchmark; C3 remains inconclusive. [literature: atlas-based features; Harvard–Oxford]
5. **Individual differences are attenuated, identification is at ceiling.** Identification is not evidence of clinically
   relevant traits. [literature: fingerprinting]
6. **Clinical utility is a separate dimension.** Strong condition discrimination did not translate into strong
   psychopathology prediction in the retained models; no causal claim about smoothing. [literature: psychopathology
   prediction from fMRI in youth]
7. **Methodological transparency.** Atlas-orientation correction; historical pilot exposure of 14 reserve participants;
   rejection of alternative representations was a methodological selection decision; incidental phenotype display.
8. **Task-dependent recommendations** (final_representation_decision_matrix.tsv); no universally optimal representation.
9. **Limitations and future work** (manuscript_limitations.md): single dataset, two training sites, split-half not
   test–retest; no external validation was performed.
"""

    limitations = "# Manuscript limitations (evidence package; Stage 7B)\n\n" + "\n".join(
        f"- **{r.limitation_id} ({r.domain}).** {r.limitation}" for r in T["_lim"].itertuples(index=False)) + "\n"

    conclusion = f"""# Conclusion draft (PROVISIONAL — pending verified literature review)

Across six separately reported dimensions, compact, broadly smoothed PSC-SD variability maps traded original spatial detail
and between-person variance for much higher temporal-subset agreement while retaining strong Rest-versus-Movie information.
The 8-mm D8 representation ({K['d8_grid']:,} grid samples, ≈{K['d8_red']:.0f}-fold fewer than the native grid) achieved
{100 * bD8['acc']:.2f}% paired ordering accuracy in a locked held-out participant evaluation within HBN (95% CI
{ci3(bD8['lo'], bD8['hi'])}). However, the prespecified noninferiority of D8 and G12 relative to the matched-support original
G0m, and of D8 relative to G12, was not established: the evidence is inconclusive, not evidence of inferiority. Corrected
anatomical summaries were the most discriminative representation descriptively. Which representation to use depends on the
task; no representation is universally optimal.
"""

    abstract = f"""# Provisional abstract (PROVISIONAL — must be revised after the literature review; no novelty claim)

**Background.** Spatial smoothing and downsampling are often used to make functional brain images more reliable and compact,
but higher reliability does not guarantee preservation of experimental or individual information.
**Methods.** Using Healthy Brain Network Rest and Movie fMRI, we converted 4D recordings into nuisance-adjusted
percent-signal-change standard-deviation (PSC-SD) maps and compared original, mask-aware Gaussian (2–12 mm), prefiltered
downsampled (4–8 mm), spatial-component and anatomical-regional representations on six separately reported dimensions:
temporal-subset agreement, original-image fidelity, Rest/Movie informativeness, individual-difference preservation, spatial
compactness and clinical utility. Development analyses used 449 participants (reliability confirmation in a nonoverlapping
389); a locked evaluation used 121 held-out participants.
**Results.** Broad smoothing (12 mm) raised within-participant split-half agreement of signed change maps from
{g0m['within_signed_agreement']:.2f} to {g12['within_signed_agreement']:.2f} while retaining ≈{100 * g12['between_person_variance_retention']:.0f}%
of between-person variance. In held-out participants all representations showed strong paired Rest/Movie ordering
({acc_range[0]:.2f}–{acc_range[1]:.2f}); the 8-mm downsampled representation ({K['d8_grid']:,} samples) reached {bD8['acc']:.3f}
(95% CI {ci3(bD8['lo'], bD8['hi'])}), but prespecified noninferiority to the original was not established for any of three
comparisons. Anatomical regional summaries had the highest observed accuracy ({bA4['acc']:.3f}). Retained clinical models
showed small explained variance.
**Conclusions.** Reliability gains from smoothing coincide with substantial attenuation of individual variation; condition
information is largely retained, but formal noninferiority in held-out participants remains uncertain.
"""

    litreq = """# Literature review requirements (no references are supplied; none may be invented)

Each item lists a statement in the evidence package that requires verified citations before submission.

| topic | statements needing support | where used |
|---|---|---|
| Healthy Brain Network dataset | cohort description, acquisition sites, Movie stimulus | Methods M1 |
| fMRIPrep and MNI152NLin6Asym preprocessing | input derivatives | M2 |
| Framewise displacement and motion censoring thresholds | FD > 0.5 mm, contamination limits | M2 |
| aCompCor and 24-parameter motion models | nuisance model | M2 |
| Percent signal change normalization; low-baseline instability | PSC definition; low-baseline effects | M2, R2 |
| BOLD signal variability (SD) as a brain measure | rationale for PSC-SD maps | Introduction, M2 |
| Rest versus naturalistic movie viewing differences | Rest/Movie contrast | Introduction, R4 |
| Split-half versus test–retest reliability; ICC | distinction of reliability types | M4, limitations |
| Spatial smoothing effects on reliability, autocorrelation and spatial specificity | central trade-off | R3, discussion |
| Normalized (mask-aware) convolution / masked smoothing | mask-aware Gaussian | M3 |
| Anti-aliasing / prefiltered downsampling (sampling theory) | D4–D8 construction | M3 |
| Harvard–Oxford atlas | A4 regions | M3 |
| Regional homogeneity (ReHo) and seed-based connectivity | A10a/A10b reference representations | M5 |
| Paired two-alternative ranking and AUROC (Wilcoxon–Mann–Whitney relation) | paired ordering accuracy | M5 |
| Nested cross-validation and data leakage in neuroimaging ML | development design | M5 |
| Noninferiority designs, margin choice, multiplicity (Bonferroni) | benchmark design | M7 |
| Stratified bootstrap confidence intervals | inference | M5, M7 |
| Selection-conditional optimism (winner's curse) | development-to-benchmark shift | Discussion 3 |
| Locked / preregistered held-out evaluation practices | benchmark framing | M7, discussion |
| Functional fingerprinting / participant identification | identification at ceiling | R3, discussion |
| Reliability–validity trade-off in individual-differences neuroscience | central thesis | Introduction, discussion |
| fMRI prediction of externalizing/internalizing psychopathology in youth (CBCL) | clinical dimension | R6, discussion |
| Compression / dimensionality reduction of neuroimaging data | compactness framing | Introduction, M3 |
| Atlas orientation / array-ordering pitfalls (C vs Fortran order) | correction disclosure | limitations |
| Any statement of novelty or "first" | none currently made | — |
"""
    return dict(methods=methods, results=results, discussion=discussion, limitations=limitations,
                conclusion=conclusion, abstract=abstract, litreq=litreq)


# ---------------------------------------------------------------------------------------------------------------
# 7. reproducibility manifest
# ---------------------------------------------------------------------------------------------------------------
def repro_manifest(V, reg):
    def f(p):
        p = resolve(p)
        return dict(path=rel(p), sha256=sha(p)) if p.exists() else dict(path=rel(p), sha256="MISSING")

    scripts = {
        "production_preprocessing": [f(ROOT / "scripts/preprocessing/stage_2/scripts/stage_2.py"),
                                     f(ROOT / "metadata/preprocessing_motion_policy_v02.json")],
        "stage_1_to_4_reproduction": [f(A / "shared/reproduction_consolidation.py"), f(A / "shared/reproduction_consolidation.slurm"),
                                      f(A / "stage_2_reliability/scripts/reconfiguration_feasibility.py"),
                                      f(A / "stage_2_reliability/slurms/reconfiguration_feasibility.slurm"),
                                      f(A / "stage_3_normalization/scripts/reconfiguration_diagnostics.py"),
                                      f(A / "stage_3_normalization/slurms/reconfiguration_diagnostics.slurm"),
                                      f(A / "stage_3_normalization/scripts/normalization_robustness.py"),
                                      f(A / "stage_3_normalization/slurms/normalization_robustness.slurm")],
        "stage_2B": [f(A / "stage_2_reliability/scripts/multiscale_reliability.py"), f(A / "stage_2_reliability/slurms/multiscale_reliability.slurm")],
        "stage_5A": [f(A / "stage_5_condition_information/scripts/condition_information.py"),
                     f(A / "stage_5_condition_information/slurms/condition_information.slurm"),
                     f(A / "stage_5_condition_information/scripts/a10_source_audit.py")],
        "stage_5B": [f(A / "stage_5_condition_information/scripts/multiscale_condition_information.py"),
                     f(A / "stage_5_condition_information/slurms/multiscale_condition_information.slurm")],
        "atlas_correction": [f(A / "stage_5_condition_information/scripts/atlas_orientation_correction.py"),
                             f(A / "stage_5_condition_information/slurms/atlas_orientation_correction.slurm"),
                             f(A / "shared/atlas_indexing.py")],
        "stage_7A_and_stage_4": [f(S7 / "scripts/integrated_evaluation.py"), f(S7 / "slurms/integrated_evaluation.slurm")],
        "independence_audit": [f(S7 / "scripts/benchmark_independence_audit.py"), f(S7 / "scripts/benchmark_independence_compile.py")],
        "locked_benchmark": [f(SOURCE_ANALYSIS / "stage_5_condition_information/scripts/locked_benchmark.py"), f(S7 / "slurms/locked_benchmark.slurm")],
        "stage_7B": [dict(path=rel(SELF), sha256=sha(SELF)), f(S7 / "slurms/final_synthesis.slurm")],
    }
    configs = [f(A / p) for p in ["config/cohorts.json", "config/methodological_roster_60.tsv", "config/development_cohort_449.tsv",
                                   "config/confirmation_cohort_389.tsv", "config/development_folds_449.tsv",
                                   "config/feasibility_config_9128063.json", "config/diagnostics_config_9236822.json",
                                   "config/normalization_config_9287169.json", "config/simulation_config_9287169.json"]]
    configs += [f(ROOT / "metadata/stage4_predictive_benchmark_v01.json"),
                f(ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/plan.json"),
                f(f"{S5B}/config.json"), f(f"{BEN}/config.json"), f(f"{BEN}/approved_methodology_freeze.json")]
    results = {
        "Stage 1 representation audit": dict(job="9335499", dir=S1, retain=["report.md", "completion.json", "verification.tsv"]),
        "Stage 2A historical reliability": dict(job="9335499", dir=S2A, retain=["feasibility_decision.json", "report"]),
        "Stage 3 diagnostics / normalization": dict(job="9335500 / 9335501", dir=f"{S3D}; {S3N}", retain=["decision json", "tables", "figures"]),
        "Stage 4 consolidation": dict(job="10111715", dir=S4C, retain=["all"]),
        "Stage 2B confirmation": dict(job="9868863 (+ resume 9874000)", dir=S2B, retain=["all tables", "log_resume_9874000.txt"]),
        "Stage 5A (original; superseded anatomical values)": dict(job="9360273", dir=S5A, retain=["all (historical)"]),
        "Stage 5B": dict(job="9852405", dir=S5B, retain=["all; out_of_fold_predictions.tsv.gz"]),
        "Atlas correction (authoritative 5A anatomical values)": dict(job="9894342", dir=COR, retain=["authoritative_results_manifest.json", "corrected_*"]),
        "Stage 6 clinical manifest": dict(job="retained", dir="stage_6_clinical_information/results", retain=["clinical_results.tsv", "clinical_manifest.json"]),
        "Stage 7A": dict(job="10111715", dir=S7A, retain=["all (incl. proposed freeze, preserved)"]),
        "Independence audit": dict(job="10184263", dir=AUD, retain=["all"], manifest_sha256=EXPECT["AUDIT_MANIFEST"]),
        "Locked benchmark": dict(job="10188138", dir=BEN, retain=["all; final_models.npz (288 MB) and model_supports.npz are the only model artifacts"],
                                 freeze_sha256=EXPECT["BEN_FREEZE"], models_sha256=EXPECT["BEN_MODELS"],
                                 predictions_sha256=EXPECT["BEN_PRED"], report_sha256=EXPECT["BEN_REPORT"]),
    }
    cl = V["cleanup"]
    deleted = {k: dict(files=v.get("files"), bytes=v.get("bytes"), regeneration=cl["regeneration"].get(k, ""))
               for k, v in cl["deleted"].items()}
    man = dict(
        created_by=rel(SELF), job=JOB, date=time.strftime("%Y-%m-%d"),
        required_inputs=dict(
            production_maps="processed/variability_sd/sub-<ID>/{rest_sd,movie_sd,shared_mask}.nii.gz (production Stage 2; frozen; must be retained)",
            raw_inputs="data/HBN_fMRIPrep-Func (fMRIPrep derivatives; needed only to regenerate production maps or temporal subsets)",
            atlas=f(ROOT / "scripts/preprocessing/stage_3/ISC/results/isc_production_exp/7793951/frozen/atlas.npy"),
            atlas_note="rows are C-order flattened; index with shared/atlas_indexing.py",
            emotion_maps="processed/emotion_aware/w2_rms_v01 (Stage 6 only)"),
        scripts_and_wrappers=scripts, frozen_configurations=configs, authoritative_results=results,
        model_artifacts=dict(locked_benchmark=dict(path=f"{BEN}/final_models.npz", sha256=EXPECT["BEN_MODELS"]),
                             supports=f(f"{BEN}/model_supports.npz"),
                             note="development cross-validation models were not persisted; they are regenerable from Stage 5A/5B scripts and frozen folds"),
        regenerable_intermediates=["Stage 5B derived representations (computed on the fly from production maps)",
                                   "Stage 2B temporal subsets (manifest frozen from confounds; regenerated from 4D data)",
                                   "locked benchmark memmaps (written to $SLURM_TMPDIR; not retained)"],
        deleted_caches=dict(receipt="metadata/storage_cleanup/cleanup_receipt_20261211.json",
                            receipt_sha256=sha(ROOT / "metadata/storage_cleanup/cleanup_receipt_20261211.json"),
                            categories=deleted, note="not regenerated in Stage 7B; regeneration not required to reproduce the reported results except where stated"),
        historical_corrections=["atlas orientation 9894342", "Stage 2B resume 9874000", "benchmark claims wording (Stage 7B DV06)"],
        independence_audit=dict(dir=AUD, manifest_sha256=EXPECT["AUDIT_MANIFEST"]),
        approved_benchmark_freeze=dict(path=f"{BEN}/approved_methodology_freeze.json", sha256=EXPECT["BEN_FREEZE"]),
        source_checksums="final_authoritative_source_registry.tsv",
        reproduce_each_major_result={
            "reliability (Stage 2B)": "production maps + data/HBN_fMRIPrep-Func confounds/BOLD + multiscale_reliability.py + config/confirmation_cohort_389.tsv",
            "condition information (5A corrected)": "production maps + atlas.npy + condition_information.py + atlas_orientation_correction.py + folds",
            "multiscale NI (5B)": "production maps + multiscale_condition_information.py + folds",
            "locked benchmark": "production maps (449 + 121) + atlas.npy + locked_benchmark.py + approved freeze; re-execution is NOT authorized",
            "Stage 7A/7B integration": "the result directories above (no images needed)",
        },
        output_checksums="completion.json of this run",
    )
    return man


# ---------------------------------------------------------------------------------------------------------------
# 8. verification of the synthesis
# ---------------------------------------------------------------------------------------------------------------
NEG = ("not ", "no ", "never", "must not", "rather than", "instead of", "unsupported", "does not", "without", "neither",
       "replac", "correct", "cannot", "nor ", "not:", "is not", "are not", "n't")


def phrase_scan(text, phrase):
    bad = []
    low = text.lower()
    for m in re.finditer(re.escape(phrase.lower()), low):
        win = low[max(0, m.start() - 120): m.start()]
        if not any(n in win for n in NEG):
            bad.append(low[max(0, m.start() - 60): m.end() + 30].replace("\n", " "))
    return bad


def verify(V, T, K, claims, cohorts, rsum, bsum, tx, figinv, figsrc, tabinv, reg, repro):
    # corrected anatomical results
    cor = V["cor"]
    cis = T["7a_condition_information_summary"]
    for a in ["A2", "A4", "A8", "A6s1", "A6s2", "A6s3"]:
        r = cis[cis.item == a]
        ok = len(r) >= 1 and abs(float(r.paired_accuracy.iloc[0]) - float(cor.loc[a, "paired_ordering_accuracy"])) < 1e-9
        check("anatomy", f"corrected {a} paired accuracy in Stage 7A summary equals 9894342 full precision", ok)
    a4 = float(rsum.set_index("representation").loc["A4", "paired_accuracy_449"])
    check("anatomy", "final representation summary uses corrected A4 (0.9399), not superseded 0.886",
          abs(a4 - float(cor.loc["A4", "paired_ordering_accuracy"])) < 1e-12 and abs(a4 - 0.886) > 0.01, a4)
    a8 = float(cor.loc["A8", "paired_ordering_accuracy"])
    t05 = pd.read_csv(DEST / "tables/T05_corrected_condition_information.tsv", sep="\t")
    t05a = t05[t05.item.isin(["A4", "A8"])].set_index("item").paired_accuracy
    check("anatomy", "manuscript table T05 carries corrected A4/A8 (not superseded 0.886 / 0.898)",
          abs(t05a["A4"] - round(float(cor.loc["A4", "paired_ordering_accuracy"]), 3)) < 1e-9
          and abs(t05a["A8"] - round(a8, 3)) < 1e-9 and abs(t05a["A4"] - 0.886) > 0.01 and abs(t05a["A8"] - 0.898) > 0.01)
    # seven benchmark configurations
    reg_b = V["registry"]
    hp = reg_b["hyperparameters"]
    check("benchmark", "exactly seven locked benchmark models (A4, D8, G0, G0m, G12, G4, G8)",
          reg_b["n_models"] == 7 and sorted(reg_b["models"]) == sorted(["A4", "D8", "G0", "G0m", "G12", "G4", "G8"]))
    check("benchmark", "frozen hyperparameters k=64, C=10, A4 C=1, lbfgs, training n=449",
          hp["voxel"]["pca_components"] == 64 and hp["voxel"]["C"] == 10 and hp["A4"]["C"] == 1 and hp["solver"] == "lbfgs"
          and reg_b["training"]["n_participants"] == 449)
    check("benchmark", "benchmark performance table has seven representations, n = 121 each",
          len(V["bperf"]) == 7 and set(V["bperf"].n_participants) == {121})
    # primary decisions
    for c, (d, lo) in ORIENT.items():
        k = K[c]
        check("benchmark", f"{c}: decision NOT ESTABLISHED; adjusted lower ≤ −0.03; matches orientation values",
              k["dec"] == "NOT ESTABLISHED" and k["lo"] <= -MARGIN and abs(round(k["diff"], 4) - d) < 6e-5 and abs(round(k["lo"], 4) - lo) < 6e-5,
              f"{k['diff']:+.6f} {k['lo']:+.6f}")
    check("benchmark", "no inferiority shown (all upper companions > −0.03)", all(K[c]["up"] > -MARGIN for c in ORIENT))
    fam = V["freeze"]["primary_family"]
    check("benchmark", "frozen primary family: 3 comparisons, margin 0.03, alpha 0.05/3, 20,000 replicates, seed 20268208",
          fam["contrasts"] == list(ORIENT) and fam["margin"] == MARGIN and fam["family_size_fixed"] == 3
          and V["freeze"]["bootstrap"]["replicates"] == 20000 and V["freeze"]["bootstrap"]["seed"] == 20268208)
    # sensitivity
    M = V["membership"]
    check("sensitivity", "cohort counts 121 / 14 / 107 / 108 / 107∩108 = 99 / exposed∩108 = 9 / listing-only 2",
          (M["n121"], M["n_exposed"], M["n107"], M["n108"], M["n107_108"], M["n_exposed_108"], M["n_listing"]) == (121, 14, 107, 108, 99, 9, 2))
    sens_cols = [set(V["sens"][c].columns) for c in ("107", "108")]
    check("sensitivity", "sensitivity tables carry no decision column; no sensitivity row is confirmatory",
          all("decision" not in s_ for s_ in sens_cols) and not bsum[bsum.cohort.isin(["isc_108", "strict_107"])].decision.astype(str).str.strip().ne("").any())
    prim_claims = claims[claims.claim_id.isin(["BEN-I1", "BEN-I2", "BEN-I3"])]
    check("sensitivity", "primary claim statuses derive only from primary_121 decisions",
          prim_claims.statistical_status.str.startswith("NOT ESTABLISHED").all() and prim_claims.cohort.eq("benchmark 121").all())
    # geometry
    check("geometry", "D8 grid 23×28×23 = 14,812; native 902,629; reduction 60.94",
          K["d8_grid"] == 23 * 28 * 23 == 14812 and K["native_grid"] == 91 * 109 * 91 and abs(K["d8_red"] - 902629 / 14812) < 1e-9)
    check("geometry", "valid-support reduction ≈ 65 (distinct from full-grid reduction)", 60 < K["d8_valid_red"] < 70 and abs(K["d8_valid_red"] - K["d8_red"]) > 1)
    # amplitude / variance interpretation
    t12 = K["t_G12"]
    check("amplitude", "G12 between-person variance retention ≈ 24%; fold quantities 49 (median) / 25 (total) / 4.2 (between)",
          abs(t12["between_person_variance_retention"] - 0.2386) < 1e-3 and round(t12["error_variance_reduction_fold_median"]) == 49
          and round(t12["error_variance_reduction_fold_total"]) == 25 and round(t12["between_variance_reduction_fold"], 1) == 4.2)
    allt = "\n".join(tx.values())
    rtx = tx["results"].replace("\n", " ")
    check("amplitude", "text distinguishes median-ratio, total-ratio and between-variance folds",
          "per-coordinate ratio" in rtx and "total variances" in rtx and "not interchangeable" in rtx)
    # separation of evidence tiers
    tiers = set(claims.evidence_tier)
    check("separation", "claims separate development and locked-benchmark evidence tiers",
          any("development" in t_ for t_ in tiers) and any("locked held-out" in t_ for t_ in tiers))
    check("separation", "benchmark summary contains only benchmark rows (no pooled development predictions)",
          bsum.source.str.contains("locked_benchmark_v01/10188138").all())
    # clinical
    clin = claims[claims.claim.str.contains("psychopathology|clinical", case=False)]
    check("clinical", "clinical claims are unsupported or descriptive only",
          clin.section.isin(["unsupported"]).all() and len(clin) >= 2)
    check("clinical", "no causal smoothing→clinical statement in text",
          not phrase_scan(allt, "smoothing caused") and not phrase_scan(allt, "smoothing improves psychopathology"))
    # exposure
    ex = V["exposure"]
    check("exposure", "historical exposure disclosed: 14 = 11 representation + 3 preprocessing/QC",
          ex["n_pilot_processed"] == 14 and ex["representation_pilot"] == 11 and ex["preprocessing_pilot"] == 3
          and "11 in the non-predictive Stage 3 representation pilot" in tx["methods"].replace("\n", " "))
    check("exposure", "selection-decision disclosure and incidental phenotype display recorded",
          T["_lim"].limitation.str.contains("methodological selection decision").any()
          and T["_lim"].limitation.str.contains("internalizing value").any())
    check("exposure", "wording correction recorded (not overwriting locked artifact)",
          claims.claim.str.contains("reverses the sign").any()
          and sha(resolve(BEN) / "benchmark_claims_registry.tsv") == json.loads((resolve(BEN) / "completion.json").read_text())["outputs"]["benchmark_claims_registry.tsv"])
    # forbidden / unsafe phrasing
    scan = "\n".join(v for k, v in tx.items() if k != "litreq")  # literature topics name concepts, not claims
    for ph in ["external validation", "equivalen", "universally optimal", "independent replication", "agree in direction",
               "test–retest reliability", "first-of-its-kind", "for the first time", "novel ", "shannon",
               "formally superior", " inferior to g0m", "minimum detectable", "untouched"]:
        bad = phrase_scan(scan, ph)
        check("wording", f"no affirmative use of '{ph}' in manuscript text", not bad, bad[:2])
    # consistency claims ↔ tables ↔ text
    for c in ORIENT:
        k = K[c]
        s1 = f"{k['diff']:+.4f}"
        s2 = f"{k['lo']:+.4f}"
        t11 = pd.read_csv(DEST / "tables/T11_benchmark_primary_noninferiority.tsv", sep="\t").set_index("contrast")
        check("consistency", f"{c} difference/bound identical in results text, claims registry and Table T11",
              s1 in tx["results"] and s2 in tx["results"]
              and s2 in claims.set_index("claim_id").loc[f"BEN-I{list(ORIENT).index(c) + 1}", "supporting_evidence"]
              and abs(t11.loc[c, "bonferroni3_one_sided_lower"] - round(k["lo"], 4)) < 1e-12)
    check("consistency", "D8 benchmark accuracy 0.9008 with CI ≈ 0.843–0.950 in text and summary",
          f"{K['b_D8']['acc']:.4f}" in tx["results"] and f"{K['b_D8']['lo']:.3f}–{K['b_D8']['hi']:.3f}" == "0.843–0.950")
    check("consistency", "A4 values consistent: development ≈0.940, benchmark ≈0.967, subsets ≈0.963",
          round(K["c_A4"]["acc"], 3) == 0.940 and round(K["b_A4"]["acc"], 3) == 0.967
          and round(K["sens"][("108", "A4")].paired_ordering_accuracy, 3) == 0.963 and round(K["sens"][("107", "A4")].paired_ordering_accuracy, 3) == 0.963)
    check("consistency", "C3 preserved as inconclusive (adjusted CI includes 0)", "inconclusive" in str(K["C3"]["status"]).lower()
          and K["C3"]["lo"] < 0 < K["C3"]["hi"]
          and all(not str(st).startswith("COMPLETE") for st in claims.statistical_status)
          and claims.set_index("claim_id").loc["DEV-I1", "section"] == "inconclusive")
    check("consistency", "D6-versus-G9 exception retained", str(K["fs_D6"]["dec"]).lower().startswith("not")
          and "D6-versus-G9" in tx["results"])
    check("consistency", "decision matrix does not designate D8 as established replacement",
          "established noninferior replacement" in " ".join(build_decision_matrix(K).not_recommended_for))
    # figures and tables provenance
    check("figures", "every figure slot has files and a source-registry entry",
          all(isinstance(x, str) and x for x in figinv.files) and set(figinv.figure_id) <= set(figsrc.figure_id))
    check("figures", "copied figures are byte-identical to verified sources",
          all(r.sha256 == r.source_figure_sha256 for r in figsrc.itertuples() if r.origin.startswith("verified copy")))
    check("figures", "development and benchmark noninferiority figures are separately labelled",
          figinv.set_index("figure_id").loc["Fig6", "caption"].startswith("DEVELOPMENT")
          and figinv.set_index("figure_id").loc["Fig8B", "caption"].startswith("LOCKED BENCHMARK"))
    check("figures", "all five benchmark figures included regardless of result",
          sum(figsrc.source_figure.astype(str).str.contains("locked_benchmark_v01/10188138/figures/.*png", regex=True)) == 5)
    check("tables", "14 manuscript tables, each traced to sources", len(tabinv) == 14 and tabinv.sources.str.len().gt(5).all())
    # access restrictions
    bad_reads = [p for p in READS if any(s in p for s in ("/processed/", "/data/", "phenotyp", ".nii", "predictions.tsv.gz", "/models/"))]
    check("access", "no image, raw fMRI, reserve image, phenotype or prediction file opened for content", not bad_reads, bad_reads[:3])
    check("access", "no model-fitting or imaging library loaded (sklearn, nibabel, nilearn)",
          not any(m in sys.modules for m in ("sklearn", "nibabel", "nilearn")))
    check("access", "source registry complete and all checksums verified", reg.match.all(), reg[~reg.match].source_id.tolist()[:5])


# ---------------------------------------------------------------------------------------------------------------
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    log(f"Stage 7B final synthesis; job {JOB}; smoke {SMOKE}; dest {DEST}")
    reg, comp7a, compb = sources()
    if not all(c["status"] == "PASS" for c in CHECKS):
        raise SystemExit("source verification failed — stopping before synthesis")
    V, T = load()
    K = V_keys(V, T)
    cohorts = build_cohorts(V, T)
    rsum = build_representation_summary(V, T)
    bsum = build_benchmark_summary(V, T)
    claims = build_claims(V, T, K)
    lim = build_limitations(T, K, V)
    T["_lim"] = lim
    dm = build_decision_matrix(K)
    dev = build_deviations()
    write_tsv(cohorts, "final_cohort_accounting.tsv")
    write_tsv(rsum, "final_representation_summary.tsv")
    write_tsv(bsum, "final_benchmark_summary.tsv")
    write_tsv(claims, "final_claims_registry.tsv")
    write_tsv(lim, "final_limitations_registry.tsv")
    write_tsv(dm, "final_representation_decision_matrix.tsv")
    write_tsv(dev, "methodological_deviations.tsv")
    figinv, figsrc = make_figures(V, T, K)
    write_tsv(figinv, "figure_inventory.tsv")
    write_tsv(figsrc, "figure_source_registry.tsv")
    tabinv = manuscript_tables(V, T, K, cohorts, rsum, bsum, lim)
    write_tsv(tabinv, "manuscript_table_inventory.tsv")
    tx = texts(V, T, K)
    for k, n in [("methods", "manuscript_methods.md"), ("results", "manuscript_results.md"),
                 ("discussion", "manuscript_discussion_outline.md"), ("limitations", "manuscript_limitations.md"),
                 ("conclusion", "manuscript_conclusion_draft.md"), ("abstract", "abstract_provisional.md"),
                 ("litreq", "literature_review_requirements.md")]:
        write_text(n, tx[k])
    repro = repro_manifest(V, reg)
    write_text("final_reproducibility_manifest.json", json.dumps(repro, indent=1, default=str, ensure_ascii=False) + "\n")
    write_tsv(reg, "final_authoritative_source_registry.tsv")
    verify(V, T, K, claims, cohorts, rsum, bsum, tx, figinv, figsrc, tabinv, reg, repro)
    # final re-check: locked and historical outputs unchanged at end of run
    comp_b2 = json.loads((resolve(BEN) / "completion.json").read_text())
    changed = [n for n, s_ in comp_b2["outputs"].items()
               if (state_json_reconstructed_sha(resolve(BEN) / n).rstrip("*") if n == "state.json" else sha(resolve(BEN) / n)) != s_]
    check("integrity", "locked benchmark outputs unchanged at end of run", not changed, changed)
    changed7 = [n for n, s_ in comp7a["outputs"].items() if sha(resolve(S7A) / n) != s_]
    check("integrity", "Stage 7A outputs unchanged at end of run", not changed7, changed7)
    k = K
    cfg = dict(job=JOB, smoke=SMOKE, experiment=EXPERIMENT, implementation=rel(SELF), implementation_sha256=sha(SELF),
               python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__,
               scope="result-level synthesis and documentation only; no fitting, prediction, image processing, reserve or phenotype access",
               sources=dict(stage7a=S7A, stage4=S4C, audit=AUD, benchmark=BEN), margin=MARGIN,
               stage7a_registry_sha256=sha(resolve(S7A) / "authoritative_source_registry.tsv"))
    write_text("config.json", json.dumps(cfg, indent=1) + "\n")
    ver = pd.DataFrame(CHECKS)
    write_tsv(ver, "verification.tsv")
    npass, ntot = int((ver.status == "PASS").sum()), len(ver)
    # report
    rep = report_md(V, T, K, claims, figinv, tabinv, ver, reg)
    write_text("report.md", rep)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    outs = {}
    for p in sorted(DEST.rglob("*")):
        if p.is_file() and p.name not in ("completion.json", "log.txt") and not p.name.endswith(".tmp"):
            outs[str(p.relative_to(DEST))] = sha(p)
    comp = dict(status="COMPLETE" if npass == ntot else "COMPLETE WITH FAILURES", job=JOB, smoke=SMOKE, checks=ntot,
                passed=npass, failed=ntot - npass, runtime_s=round(time.time() - T0, 1), peak_rss_mb=round(peak, 1),
                implementation_sha256=sha(SELF), report_sha256=outs["report.md"], outputs=outs)
    write_text("completion.json", json.dumps(comp, indent=1) + "\n")
    log(f"done: {npass}/{ntot} PASS; peak RSS {peak:.0f} MB")


def report_md(V, T, K, claims, figinv, tabinv, ver, reg):
    M = V["membership"]
    npass = int((ver.status == "PASS").sum())
    sec = claims.groupby("section").size().to_dict()
    rows = "\n".join(f"| {c} | {K[c]['diff']:+.4f} | {K[c]['lo']:+.4f} | {K[c]['up']:+.4f} | {K[c]['disc']} | {K[c]['dec']} |" for c in ORIENT)
    return f"""# Stage 7B — Final scientific synthesis (job {JOB}{' — SMOKE' if SMOKE else ''})

Result-level synthesis and documentation only. No model was fitted or applied, no image or raw recording was read, no
reserve image or phenotype value was accessed, and no new confirmatory test was run. The empirical investigation is complete;
the manuscript and literature review are not.

## 1. Source verification
{len(reg)} source files verified against recorded SHA-256 ({int(reg.match.sum())} match): the 66 Stage 7A registry sources,
all Stage 7A and Stage 4 consolidation outputs, the independence audit (manifest {EXPECT['AUDIT_MANIFEST'][:12]}…) and every
locked benchmark output (report {EXPECT['BEN_REPORT'][:12]}…, freeze {EXPECT['BEN_FREEZE'][:12]}…). Superseded anatomical
values (pre-9894342) are excluded except in the correction context.

## 2. Principal conclusions
- Filtering trades original detail and between-person variance for agreement: G12 within-participant signed agreement
  {K['r_G12']['within_signed_agreement']:.3f} vs G0m {K['r_G0m']['within_signed_agreement']:.3f}; ≈{100 * K['r_G12']['between_person_variance_retention']:.0f}% of between-person variance retained;
  disagreement variance ≈{K['t_G12']['error_variance_reduction_fold_median']:.0f}-fold lower (median ratio) / ≈{K['t_G12']['error_variance_reduction_fold_total']:.0f}-fold (totals); between-person variance ≈{K['t_G12']['between_variance_reduction_fold']:.1f}-fold lower.
- Held-out condition discrimination is strong for all seven representations; D8 {K['b_D8']['acc']:.4f} (95% CI {ci3(K['b_D8']['lo'], K['b_D8']['hi'])}) with {K['d8_grid']:,} of {K['native_grid']:,} grid samples.
- The prespecified benchmark noninferiority claims were not established (inconclusive; inferiority not shown):

| comparison | difference | adjusted lower (Bonf. 3) | adjusted upper companion | discordant | decision |
|---|---|---|---|---|---|
{rows}

- Corrected A4 had the highest observed accuracy (development {K['c_A4']['acc']:.3f}; benchmark {K['b_A4']['acc']:.3f}); no formal superiority claim; C3 inconclusive.
- Clinical utility is a separate dimension: retained models have small R²; not a controlled scale comparison.
- Sensitivity subsets (108, 107) are descriptive and overlapping; no subset reverses the sign of a primary contrast estimate,
  although G12 versus G0m equals zero in the 107 (wording correction DV06; locked artifact unchanged).

## 3. Cohorts
Training 449 (RU 266, CBIC 183); benchmark 121 ({site_str(M['sites121'])}); ISC-108 ({site_str(M['sites108'])}); strict-107
({site_str(M['sites107'])}); pilot-exposed 14 ({site_str(M['sites_exposed'])}; 11 representation pilot, 3 preprocessing/QC).

## 4. Claims registry
{sec.get('supported', 0)} supported, {sec.get('inconclusive', 0)} inconclusive and {sec.get('unsupported', 0)} unsupported
claims (`final_claims_registry.tsv`, superseding the Stage 7A interpretation-level registry).

## 5. Figures
{md_table(figinv[['figure_id', 'slot', 'caption', 'source_job']])}

## 6. Manuscript tables
{md_table(tabinv[['table_id', 'name', 'rows', 'sources']])}

## 7. Evidence package
manuscript_methods.md, manuscript_results.md, manuscript_discussion_outline.md (provisional), manuscript_limitations.md,
manuscript_conclusion_draft.md (provisional), abstract_provisional.md (provisional), literature_review_requirements.md.

## 8. Verification
{npass}/{len(ver)} checks PASS.

{md_table(ver[['group', 'check', 'status']])}
"""


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)

# ---------------------------------------------------------------------------------------------------------------
# Copy-paste Slurm commands (run from stage_7_integrated_evaluation/)
#
#   cd /scratch/taosif/HBN_FMRI/analysis/multiscale_information_preservation/stage_7_integrated_evaluation
#   # smoke (writes results/final_scientific_synthesis_v01_smoke/<JOB>/)
#   sbatch --export=ALL,SMOKE=1,EXPERIMENT_NAME=final_scientific_synthesis_v01 slurms/final_synthesis.slurm
#   # authoritative run (writes results/final_scientific_synthesis_v01/<JOB>/)
#   sbatch --export=ALL,EXPERIMENT_NAME=final_scientific_synthesis_v01 slurms/final_synthesis.slurm
#   # monitor
#   sacct -j <JOB> -o JobID,State,Elapsed,MaxRSS,AllocCPUS,TotalCPU
# ---------------------------------------------------------------------------------------------------------------
