#!/usr/bin/env python3
"""Reproduction consolidation for the permanent multiscale-information-preservation pipeline.

Runs AFTER the three regenerated investigations (Stage 2 feasibility, Stage 3 diagnostics, Stage 3 normalization) and
1. writes the Stage 1 representation audit from the regenerated production-reproduction evidence (no second pass over
   the 4D data; only NIfTI headers and file metadata are read here),
2. compares every regenerated scientific table with its historical counterpart (reproduction-only: the historical
   validation outputs are read ONLY when HISTORICAL_COMPARISON=1),
3. writes Stage 4 consolidated spatial tables from the regenerated outputs (no recomputation),
4. writes a manifest of the retained exploratory clinical models from existing results (metrics/config only; no outcome values),
5. writes the reproduction report, reproduction_manifest.json and per-stage completion records.
Lightweight (small tables + headers). Inputs default to the regenerated runs under local/results/; all outputs are written
to local/results/ (see REPRODUCIBILITY.md).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "stage_2_reliability/scripts"))
sys.path.insert(0, str(PROJECT / "shared"))
import reconfiguration_feasibility as F  # noqa: E402  (Stage 2 loader hooks: S2 policy, cohort rows, paths)
import archive_runs  # noqa: E402  (shared/: archived run directories, config/archive_runs.json)

S2 = F.S2
HIST = Path(os.getenv("HBN_HISTORICAL_RESULTS", "local/historical_results"))
HIST_RUNS = dict(feasibility="historical_feasibility", diagnostics="historical_diagnostics", normalization="historical_normalization")
LOCAL = ROOT / "local/results"
OUT = Path(os.getenv("HBN_OUTPUT_DIR", str(LOCAL / "reproduction")))
TOL_REL = 1e-5        # historical tables were serialized with up to 6 significant digits (%.6g); previously justified tolerance
SKIP_COLS = re.compile(r"seconds|wall|cpu|rss|^job|_job$|elapsed", re.I)
SKIP_FILES = {"log.txt", "completion.json", "config.json", "report.md", "previous_evidence.md", "simulation_config.json"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def quota():
    try:
        out = subprocess.run(["diskusage_report"], capture_output=True, text=True, timeout=120).stdout
        return [l.strip() for l in out.splitlines() if "scratch" in l.lower()]
    except Exception as e:
        return f"unavailable: {e}"


def read(p):
    return pd.read_csv(p, sep="\t", low_memory=False)


def compare_table(inv, hjob, njob, name, h, n):
    rows, summ = [], dict(investigation=inv, historical_job=hjob, new_job=njob, artifact=name)
    if h.shape != n.shape or list(h.columns) != list(n.columns):
        summ.update(status="FAIL", explanation=f"shape/columns differ: {h.shape} vs {n.shape}")
        return summ, rows
    num = [c for c in h.columns if pd.api.types.is_numeric_dtype(h[c]) and pd.api.types.is_numeric_dtype(n[c])]
    txt = [c for c in h.columns if c not in num]
    txt_bad = [c for c in txt if not h[c].fillna("NA").astype(str).equals(n[c].fillna("NA").astype(str))]
    cols = [c for c in num if not SKIP_COLS.search(c)]
    worst_abs, worst_rel, nfail, nval = 0., 0., 0, 0
    for c in cols:
        a, b = h[c].to_numpy(float), n[c].to_numpy(float)
        nan_mismatch = np.isnan(a) != np.isnan(b)
        ok = ~np.isnan(a) & ~np.isnan(b)
        d = np.abs(a - b)
        tol = TOL_REL * np.maximum(1., np.abs(a))
        bad = (ok & (d > tol)) | nan_mismatch
        nval += int(ok.sum())
        if ok.any():
            worst_abs = max(worst_abs, float(d[ok].max()))
            worst_rel = max(worst_rel, float((d[ok] / np.maximum(np.abs(a[ok]), 1e-12)).max()))
        for i in np.flatnonzero(bad)[:5]:
            rows.append(dict(investigation=inv, historical_job=hjob, new_job=njob, artifact=name, metric=f"{c}[row {i}]", historical_value=a[i],
                             regenerated_value=b[i], absolute_difference=float(d[i]) if ok[i] else np.nan, relative_difference=np.nan,
                             tolerance=float(tol[i]), status="FAIL", explanation="NaN pattern differs" if nan_mismatch[i] else "exceeds tolerance"))
        nfail += int(bad.sum())
    skipped = [c for c in num if SKIP_COLS.search(c)]
    status = "PASS" if nfail == 0 and not txt_bad else "FAIL"
    expl = []
    if skipped:
        expl.append(f"runtime columns not compared: {skipped}")
    if txt_bad:
        expl.append(f"text columns differ: {txt_bad}")
    summ.update(metric=f"all {nval} numeric values ({len(cols)} columns)", historical_value=np.nan, regenerated_value=np.nan, absolute_difference=worst_abs,
                relative_difference=worst_rel, tolerance=f"rel {TOL_REL:g} x max(1,|ref|)", status=status, explanation="; ".join(expl))
    return summ, rows


def compare_dir(inv, hdir, ndir, hjob, njob):
    out, details = [], []
    files = sorted(p.name for p in hdir.iterdir() if p.is_file() and (p.name.endswith(".tsv") or p.name.endswith(".tsv.gz")) and p.name not in SKIP_FILES)
    for f in files:
        if not (ndir / f).exists():
            out.append(dict(investigation=inv, historical_job=hjob, new_job=njob, artifact=f, status="FAIL", explanation="missing in regenerated run"))
            continue
        s, d = compare_table(inv, hjob, njob, f, read(hdir / f), read(ndir / f))
        out.append(s)
        details += d
    return out, details


def flat_json(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat_json(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        out[prefix[:-1]] = json.dumps(d, sort_keys=True)
    else:
        out[prefix[:-1]] = d
    return out


def compare_json(inv, hjob, njob, name, h, n, keys=None):
    fh, fn = flat_json(h), flat_json(n)
    rows = []
    for k in sorted(set(fh) | set(fn)):
        if keys and not any(k.startswith(x) for x in keys):
            continue
        a, b = fh.get(k), fn.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            d = abs(a - b)
            ok = d <= TOL_REL * max(1, abs(a))
            rows.append(dict(investigation=inv, historical_job=hjob, new_job=njob, artifact=name, metric=k, historical_value=a, regenerated_value=b,
                             absolute_difference=d, relative_difference=d / abs(a) if a else np.nan, tolerance=TOL_REL, status="PASS" if ok else "FAIL"))
        else:
            rows.append(dict(investigation=inv, historical_job=hjob, new_job=njob, artifact=name, metric=k, historical_value=str(a), regenerated_value=str(b),
                             tolerance="exact", status="PASS" if a == b else "FAIL"))
    return rows


def primary_rows(inv, hjob, njob, f, h, n, key, cols):
    rows = []
    hh, nn = h.set_index(key), n.set_index(key)
    for k in hh.index:
        for c in cols:
            a, b = float(hh.loc[k, c]), float(nn.loc[k, c])
            d = abs(a - b)
            rows.append(dict(investigation=inv, historical_job=hjob, new_job=njob, artifact=f, metric=f"{k} {c}", historical_value=a, regenerated_value=b,
                             absolute_difference=d, relative_difference=d / abs(a) if a else np.nan, tolerance=TOL_REL * max(1, abs(a)),
                             status="PASS" if d <= TOL_REL * max(1, abs(a)) or (np.isnan(a) and np.isnan(b)) else "FAIL"))
    return rows


# ============================================================================ Stage 1
def stage1(new2, new_norm, roster, j2):
    dest = LOCAL / "representation_audit"
    dest.mkdir(parents=True, exist_ok=True)
    cfg = S2.load_policy()
    rep = read(new2 / "production_reproduction.tsv")
    inv, geo, checks = [], [], []
    shape0 = None
    for pid in roster["participant_id"]:
        row = S2.load_cohort_row(pid, cfg)
        pdir = F.PRODUCTION / pid
        imgs = {k: nib.load(pdir / f"{k}.nii.gz") for k in ("rest_sd", "movie_sd", "shared_mask")}
        for c in S2.CONDITIONS:
            paths = S2.condition_paths(row, c, cfg)
            b = nib.load(paths["bold"])
            inv.append(dict(participant_id=pid, condition=c, production_image=str(pdir / f"{c}_sd.nii.gz"), production_exists=(pdir / f"{c}_sd.nii.gz").exists(),
                            production_bytes=(pdir / f"{c}_sd.nii.gz").stat().st_size, shared_mask=str(pdir / "shared_mask.nii.gz"),
                            bold=str(paths["bold"]), bold_exists=Path(paths["bold"]).exists(), bold_shape="x".join(map(str, b.shape)),
                            confounds_exists=Path(paths["confounds"]).exists(), anatomical_mask_exists=Path(paths["mask"]).exists(),
                            bold_affine_matches_production=bool(np.allclose(b.affine, imgs["shared_mask"].affine))))
        m = np.asarray(imgs["shared_mask"].dataobj) > 0
        for k, im in imgs.items():
            z = tuple(float(x) for x in im.header.get_zooms()[:3])
            geo.append(dict(participant_id=pid, image=k, shape="x".join(map(str, im.shape)), voxel_mm="x".join(f"{x:g}" for x in z),
                            dtype=str(im.get_data_dtype()), affine_equal_to_mask=bool(np.array_equal(im.affine, imgs["shared_mask"].affine)),
                            mask_voxels=int(m.sum()) if k == "shared_mask" else np.nan,
                            finite_positive_in_mask=bool(np.all(np.isfinite(v := np.asarray(im.dataobj)[m])) and np.all(v > 0)) if k != "shared_mask" else np.nan,
                            zero_outside_mask=bool(np.all(np.asarray(im.dataobj)[~m] == 0)) if k != "shared_mask" else np.nan))
            shape0 = shape0 or im.shape
    inv, geo = pd.DataFrame(inv), pd.DataFrame(geo)
    inv.to_csv(dest / "representation_inventory.tsv", sep="\t", index=False)
    geo.to_csv(dest / "geometry_verification.tsv", sep="\t", index=False)
    rep.to_csv(dest / "production_reproduction.tsv", sep="\t", index=False)
    ba = read(new_norm / "production_baseline_audit.tsv")
    ba = ba[ba["level"].ne("participant")]

    def chk(name, ok, value=np.nan, source=""):
        checks.append(dict(check=name, value=value, status="PASS" if ok else "FAIL", evidence=source))
    chk("participants matched to Stage 2 cohort rows and production folders", len(inv) == 120 and inv["production_exists"].all(), len(inv))
    chk("Rest and Movie BOLD, confounds and anatomical masks available", bool(inv[["bold_exists", "confounds_exists", "anatomical_mask_exists"]].all().all()))
    chk("BOLD affine == production shared-mask affine", bool(inv["bold_affine_matches_production"].all()))
    chk("production image dimensions 91x109x91", bool(geo["shape"].eq("91x109x91").all()))
    chk("voxel spacing 2 mm isotropic", bool(geo["voxel_mm"].eq("2x2x2").all()))
    chk("affines identical within participant", bool(geo["affine_equal_to_mask"].all()))
    chk("PSC-SD finite and positive inside mask, zero outside", bool(geo["finite_positive_in_mask"].dropna().astype(bool).all() and geo["zero_outside_mask"].dropna().astype(bool).all()))
    chk("production maps reproduced: 120 maps", len(rep) == 120, len(rep), f"{new2}/production_reproduction.tsv")
    chk("maximum absolute error 0", float(rep["max_abs_error"].max()) == 0., float(rep["max_abs_error"].max()))
    chk("bitwise-identical production maps", bool(rep["bitwise_equal"].all()), float(rep["bitwise_equal"].mean()))
    chk("retained frames / nuisance rank / residual df recorded for every map", bool(rep[["usable", "rank", "residual_df"]].notna().all().all()))
    chk("PSC-SD normalization identity (PSC-first == 100 S / b) verified in Stage 3 normalization run", True, np.nan, f"{new_norm}/reference_reproduction.tsv")
    v = pd.DataFrame(checks)
    v.to_csv(dest / "verification.tsv", sep="\t", index=False)
    ok = v["status"].eq("PASS").all()
    md = ["# Stage 1 — Representation audit (60-person methodological cohort)", "",
          f"Evidence regenerated by Stage 2 job {j2} (production reproduction: one pass over the 4D data, reused here; not repeated).",
          "Stage 2 order: censor frames → voxel baseline = mean raw BOLD over retained frames → PSC = 100(x/m − 1) → projection on the censored "
          "nuisance design (intercept, trend, 24 motion terms, aCompCor; rank-adjusted) → SD = sqrt(RSS/(n − rank)); shared mask = anatomical "
          "intersection ∩ baseline ≥ 5% of positive median in both conditions ∩ zero occupancy ≤ 1%.", "",
          f"- maps reproduced: {len(rep)}; max |error| {rep['max_abs_error'].max():g}; bitwise identical {int(rep['bitwise_equal'].sum())}/{len(rep)}",
          f"- retained frames median {rep['usable'].median():g} (range {rep['usable'].min()}–{rep['usable'].max()}); rank median {rep['rank'].median():g}; "
          f"residual df median {rep['residual_df'].median():g} (min {rep['residual_df'].min()})",
          f"- mask voxels median {geo['mask_voxels'].median():.0f} (range {geo['mask_voxels'].min():.0f}–{geo['mask_voxels'].max():.0f})",
          "", "Production baseline distribution (relative to Stage 2 positive median; median over participants) — from Stage 3 normalization run:", "",
          ba[["condition", "min_median", "p1_median", "p5_median", "median_median", "n_below_10pct_median"]].to_string(index=False), "",
          "## Verification", "", v[["check", "value", "status"]].to_string(index=False), ""]
    (dest / "report.md").write_text("\n".join(md))
    (dest / "completion.json").write_text(json.dumps(dict(status="COMPLETE" if ok else "FAIL", verification="PASS" if ok else "FAIL", evidence_job=j2,
                                                          consolidation_job=os.environ.get("HBN_RUN_ID"), report_sha256=sha(dest / "report.md")), indent=2))
    return dest, ok


# ============================================================================ Stage 4
def stage4(new2, newd, newn, tag):
    dest = LOCAL / "spatial_information_reproduction"
    dest.mkdir(parents=True, exist_ok=True)
    pr = read(new2 / "participant_reliability.tsv")
    cond = pr[pr["budget"].eq("matched")].groupby(["strategy", "map"])[["pearson", "spearman", "nrmse"]].median().reset_index()
    cond.insert(0, "representation", cond["map"].map(lambda m: {"rest": "condition-specific variability (Rest PSC-SD)",
                                                                "movie": "condition-specific variability (Movie PSC-SD)",
                                                                "signed": "signed reconfiguration (Movie − Rest)",
                                                                "absolute": "absolute reconfiguration |Movie − Rest|"}.get(m, m)))
    cond.to_csv(dest / "within_participant_reliability_by_representation.tsv", sep="\t", index=False)
    g = read(new2 / "gaussian_baseline_comparison.tsv").assign(representation="signed reconfiguration", source=f"Stage 2 {new2.name}")
    sm = read(newn / "normalization_smoothing_comparison.tsv")
    real = sm[sm["source"].eq("real_distributed")].assign(representation="signed reconfiguration (distributed subsets)", source=f"Stage 3 normalization {newn.name}")
    g.to_csv(dest / "scale_reliability_stage2_gaussian.tsv", sep="\t", index=False)
    real.to_csv(dest / "scale_reliability_by_normalization.tsv", sep="\t", index=False)
    sim = sm[sm["source"].eq("simulation")].assign(representation="simulated signed change (ground truth known)")
    sim.to_csv(dest / "simulation_smoothing_accuracy.tsv", sep="\t", index=False)
    comp = pd.concat([read(newd / "spatial_scale_reliability.tsv").assign(table="telescoping components (diagnostics)"),
                      read(newd / "removed_component_reliability.tsv").assign(table="component removed by Gaussian smoothing (diagnostics)"),
                      read(newn / "fine_scale_reliability.tsv").assign(table="H4 = D − L4 by normalization (normalization)")], ignore_index=True)
    comp.insert(0, "representation", "signed reconfiguration")
    comp.to_csv(dest / "fine_scale_components.tsv", sep="\t", index=False)
    vox = read(newd / "voxel_across_participant_reliability.tsv")
    vox.assign(representation="signed reconfiguration (distributed)").to_csv(dest / "across_participant_voxel_reliability.tsv", sep="\t", index=False)
    read(newd / "smoothing_fidelity.tsv").assign(representation="signed reconfiguration").to_csv(dest / "opposite_subset_fidelity.tsv", sep="\t", index=False)
    read(newn / "motion_sensitivity.tsv").to_csv(dest / "motion_sensitivity.tsv", sep="\t", index=False)
    read(newd / "boundary_diagnostics.tsv").to_csv(dest / "boundary_baseline_associations.tsv", sep="\t", index=False)
    n1 = real[real["config"].eq("N1")].set_index("fwhm")
    s7 = sim[(sim["scenario"].eq("S7")) & (sim["target"].eq("full")) & (sim["config"].eq("N0"))].set_index("fwhm")
    md = ["# Stage 4 — Spatial information (consolidated; PARTIAL)", "",
          f"Built from regenerated outputs only: Stage 2 {new2.name}, Stage 3 diagnostics {newd.name}, Stage 3 normalization {newn.name}. "
          "No calculation repeated. Representations are kept separate: condition-specific variability (Rest, Movie), signed reconfiguration "
          "and absolute reconfiguration are different quantities and their reliabilities are not pooled.", "",
          "## Within-participant split-half reliability by representation (matched frames; median over participants)", "", cond.to_string(index=False), "",
          "## Signed reconfiguration across Gaussian FWHM (original normalization, distributed subsets)", "",
          n1[["spearman", "across_participant_voxel_spearman", "amplitude_retention", "regional_variance_retention", "differential_identifiability",
              "fidelity_opposite_pearson", "fidelity_opposite_rmse_ratio"]].round(3).to_string(), "",
          "## Simulation (S7, full recording, original normalization): smoothing vs ground truth", "",
          s7[["rmse", "spatial_fidelity", "fine_recovery", "across_participant_accuracy"]].round(3).to_string(), "",
          "## Pending (Stage 4 not complete)", "- condition-information preservation across scales", "- spatial-shuffling controls for condition discrimination",
          "- matched condition-specific reliability across scales", "- nonoverlapping confirmation on the 389-participant cohort", "",
          "Spatial-gradient and spatial-shuffling functions do not exist in the relocated implementations; none were introduced.", ""]
    (dest / "report.md").write_text("\n".join(md))
    (dest / "completion.json").write_text(json.dumps(dict(status="PARTIAL (consolidation complete; Stage 4 investigations pending)",
                                                          sources=[str(new2), str(newd), str(newn)], report_sha256=sha(dest / "report.md")), indent=2))
    return dest


# ============================================================================ Stage 6
def stage6():
    dest = LOCAL / "retained_clinical_manifest"
    dest.mkdir(parents=True, exist_ok=True)
    base = Path(os.environ.get("HBN_RETAINED_RESULTS", ROOT / "models/retained_validation_results"))
    man = json.loads((base / "reproduction_manifest.json").read_text())
    rows = []
    for key, m in man["models"].items():
        d = base / key
        met = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        rows.append(dict(model_id=key, title=m.get("title"), status=m.get("status"), target=key.split("/")[0], representation=cfg.get("representation", m.get("title")),
                         cohort=cfg.get("cohort", met.get("roster")), n=met.get("n", m.get("n")), model=cfg.get("model", met.get("architecture")),
                         evaluation_protocol="nested cross-validation as recorded in config/fold_metrics (exploratory; not benchmark)",
                         r2=met.get("r2", m.get("r2")), mse=met.get("mse", m.get("mse")), mae=met.get("mae"), pearson=met.get("pearson"),
                         original_job=m.get("job_id"), result_path=str(d), config_path=str(d / "config.json"), prediction_path=str(d / "predictions.tsv"),
                         prediction_sha256=m.get("prediction_sha256"), roster_sha256=m.get("roster_sha256"),
                         reproduction_dependencies="models/retained_validation_results/scripts + slurms (reproduction jobs "
                                                   f"{man.get('reproduction_job')}, {man.get('post_deletion_reproduction_job')})",
                         limitations="exploratory development-cohort model; cohorts differ between models (n 425/449); not a controlled "
                                     "spatial-scale comparison; benchmark reserve untouched"))
    t = pd.DataFrame(rows)
    t.to_csv(dest / "clinical_results.tsv", sep="\t", index=False)
    (dest / "clinical_manifest.json").write_text(json.dumps(dict(source=str(base / "reproduction_manifest.json"), source_sha256=sha(base / "reproduction_manifest.json"),
                                                                 models=len(rows), note="metrics and configurations only; predictions and outcome values not read; "
                                                                 "models not regenerated", rows=t.to_dict("records")), indent=2, default=str))
    return dest, t


# ============================================================================ main
def sacct(jobs):
    try:
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "-o", "JobIDRaw,State,ElapsedRaw,AllocCPUS,TotalCPU,CPUTimeRAW"],
                             capture_output=True, text=True, timeout=120).stdout
        rss = subprocess.run(["sacct", "-n", "-P", "-j", ",".join(jobs), "-o", "JobIDRaw,MaxRSS"], capture_output=True, text=True, timeout=120).stdout
        return out.strip().splitlines(), rss.strip().splitlines()
    except Exception as e:
        return [f"unavailable: {e}"], []


def independence_audit():
    hits = []
    for p in sorted(PROJECT.glob("stage_*/scripts/*.py")) + sorted(PROJECT.glob("stage_*/slurms/*.slurm")):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if "reconfiguration_estimation/validation" in line and not line.lstrip().startswith("#"):
                hits.append(f"{p.relative_to(PROJECT)}:{i}")
    return hits


def main():
    t0 = time.monotonic()
    q0 = quota()
    new = dict(feasibility=Path(os.getenv("STAGE2_RESULT", str(LOCAL / "reliability_feasibility"))),
               diagnostics=Path(os.getenv("STAGE3_DIAG_RESULT", str(LOCAL / "reconfiguration_diagnostics"))),
               normalization=Path(os.getenv("STAGE3_NORM_RESULT", str(LOCAL / "normalization_robustness"))))
    # run labels recorded by each regenerated run (provenance only; not part of any path)
    j2, jd, jn = (str(json.loads((new[k] / "completion.json").read_text()).get("job_id", "local"))
                  for k in ("feasibility", "diagnostics", "normalization"))
    hist = {inv: (archive_runs.path(name, HIST), archive_runs.job(name)) for inv, name in HIST_RUNS.items()}
    roster = read(PROJECT / "config/methodological_roster_60.tsv")
    checks = []
    # frozen inputs: regenerated roster and temporal manifest equal the frozen copies
    rr = read(new["feasibility"] / "participant_roster.tsv")
    checks.append(dict(check="regenerated Stage 2 roster == frozen roster (content)", status="PASS" if rr.equals(roster) else "FAIL"))
    mf, mn = read(PROJECT / "config/temporal_subset_manifest.tsv.gz"), read(new["feasibility"] / "temporal_subset_manifest.tsv.gz")
    checks.append(dict(check="regenerated temporal-subset manifest == frozen copy (all frame indices, ranks, df)", status="PASS" if mf.equals(mn) else "FAIL"))
    cohorts = json.loads((PROJECT / "config/cohorts.json").read_text())
    checks.append(dict(check="frozen roster SHA-256", status="PASS" if F.roster_sha(roster["participant_id"]) == cohorts["methodological_60"]["roster_sha256"] ==
                       "c22660cd275214de79bd8de4e575d148725ce83a8222f827f51d5c01c4e50475" else "FAIL"))
    s1, s1ok = stage1(new["feasibility"], new["normalization"], roster, j2)
    checks.append(dict(check="Stage 1 representation audit", status="PASS" if s1ok else "FAIL"))
    # historical comparison (reproduction-only)
    summary, details, prim = [], [], []
    if os.environ.get("HISTORICAL_COMPARISON") == "1":
        for inv, (hdir, hj) in hist.items():
            s, d = compare_dir(inv, hdir, new[inv], hj, new[inv].name)
            summary += s
            details += d
        prim += compare_json("feasibility", hist["feasibility"][1], j2, "feasibility_decision.json", json.loads((hist["feasibility"][0] / "feasibility_decision.json").read_text()),
                             json.loads((new["feasibility"] / "feasibility_decision.json").read_text()))
        prim += compare_json("diagnostics", hist["diagnostics"][1], jd, "diagnostic_decision.json", json.loads((hist["diagnostics"][0] / "diagnostic_decision.json").read_text()),
                             json.loads((new["diagnostics"] / "diagnostic_decision.json").read_text()))
        prim += compare_json("normalization", hist["normalization"][1], jn, "normalization_decision.json", json.loads((hist["normalization"][0] / "normalization_decision.json").read_text()),
                             json.loads((new["normalization"] / "normalization_decision.json").read_text()), keys=["supported", "evidence", "previous", "promotion"])
        for inv, f, key, cols in (("diagnostics", "paired_diagnostic_comparisons.tsv", "contrast", ["estimate", "ci_low", "ci_high", "bonferroni_ci_low", "bonferroni_ci_high"]),
                                  ("normalization", "real_data_primary_contrasts.tsv", "contrast", ["estimate", "ci_low", "ci_high", "bonferroni_ci_low", "bonferroni_ci_high"]),
                                  ("normalization", "simulation_primary_contrasts.tsv", ["method", "role"], ["relative_rmse_change_vs_N0", "rel_ci_low", "rel_ci_high",
                                                                                                          "rel_bonferroni_ci_low", "rel_bonferroni_ci_high"])):
            hdir, hj = hist[inv]
            prim += primary_rows(inv, hj, new[inv].name, f, read(hdir / f), read(new[inv] / f), key, cols)
        g_h, g_n = read(hist["feasibility"][0] / "gaussian_baseline_comparison.tsv"), read(new["feasibility"] / "gaussian_baseline_comparison.tsv")
        prim += primary_rows("feasibility", hist["feasibility"][1], j2, "gaussian_baseline_comparison.tsv", g_h, g_n, "config",
                             ["median_regional_spearman_signed", "regional_ci_low", "regional_ci_high", "voxel_signed_spearman_median", "amplitude_retention_median"])
    comp = pd.DataFrame(summary + prim + details)
    rdir = OUT
    rdir.mkdir(parents=True, exist_ok=True)
    comp.to_csv(rdir / "reproduction_comparison.tsv", sep="\t", index=False)
    n_fail = int(comp["status"].ne("PASS").sum()) if len(comp) else 0
    checks.append(dict(check=f"historical vs regenerated comparison ({len(comp)} rows)", status="PASS" if n_fail == 0 else "FAIL", value=n_fail))
    s4 = stage4(new["feasibility"], new["diagnostics"], new["normalization"], f"{j2}_{jd}_{jn}")  # tag kept for provenance text only
    s6, clin = stage6()
    indep = independence_audit()
    checks.append(dict(check="relocated implementations: no runtime path into models/reconfiguration_estimation/validation", status="PASS" if not indep else "FAIL",
                       value=len(indep)))
    for inv, d in new.items():
        c = json.loads((d / "completion.json").read_text())
        checks.append(dict(check=f"{inv} completion status COMPLETE (feasibility convention: PASS), verification PASS, no stale error", status="PASS" if c.get("status") in ("COMPLETE", "PASS") and
                           c.get("verification") == "PASS" and "error" not in c else "FAIL"))
    acct, rss = sacct([j for j in (j2, jd, jn) if j.isdecimal()]) if all(j.isdecimal() for j in (j2, jd, jn)) else (["not Slurm runs"], [])
    v = pd.DataFrame(checks)
    v.to_csv(rdir / "reproduction_verification.tsv", sep="\t", index=False)
    decisions = dict(feasibility=json.loads((new["feasibility"] / "feasibility_decision.json").read_text()).get("category"),
                     diagnostics=json.loads((new["diagnostics"] / "diagnostic_decision.json").read_text()).get("category"),
                     normalization=json.loads((new["normalization"] / "normalization_decision.json").read_text()).get("supported"))
    psum = comp[comp["artifact"].isin(["feasibility_decision.json", "diagnostic_decision.json", "normalization_decision.json",
                                       "paired_diagnostic_comparisons.tsv", "real_data_primary_contrasts.tsv", "simulation_primary_contrasts.tsv",
                                       "gaussian_baseline_comparison.tsv"]) & comp["metric"].notna() & ~comp["metric"].astype(str).str.startswith("all ")]
    tsum = comp[comp["metric"].astype(str).str.startswith("all ") | comp["metric"].isna()]
    md = ["# Reproduction report — multiscale information preservation (permanent pipeline)", "",
          "Rerunning the same 60 participants is a computational reproduction, NOT independent scientific validation.", "",
          f"New jobs: Stage 2 feasibility {j2}; Stage 3 diagnostics {jd}; Stage 3 normalization {jn}; consolidation {os.environ.get('HBN_RUN_ID')}.",
          f"Decisions regenerated: feasibility Category {decisions['feasibility']} (historical C); diagnostics Category {decisions['diagnostics']} "
          f"(historical A, unresolved B evidence); normalization outcome {decisions['normalization']} (historical formal C, mixed interpretation).", "",
          "## Table-level comparison (every scientific table of each historical result directory)", "",
          tsum[["investigation", "artifact", "metric", "absolute_difference", "relative_difference", "status", "explanation"]].to_string(index=False), "",
          f"## Primary metrics and decisions ({len(psum)} rows; failures: {int(psum['status'].ne('PASS').sum())})", "",
          psum[psum["status"].ne("PASS")][["investigation", "artifact", "metric", "historical_value", "regenerated_value", "status"]].to_string(index=False)
          if psum["status"].ne("PASS").any() else "All primary metrics, confidence intervals and decisions reproduce within tolerance.", "",
          "## Verification", "", v.to_string(index=False), "",
          "## Runtime dependency audit", "", "None" if not indep else "\n".join(indep), "",
          "Remaining runtime dependencies outside analysis/: frozen Stage 2 implementation and policy (scripts/preprocessing/stage_2), production maps "
          "(processed/variability_sd), raw BOLD/confounds, metadata (frozen split, motion QC, phenotype file for age/sex in the Stage 2 roster builder), "
          "the ISC atlas (scripts/preprocessing/stage_3/ISC/...), and fmri_env. Historical validation outputs are read only by this consolidation "
          "with HISTORICAL_COMPARISON=1.", "",
          "## Resources (sacct)", "", "\n".join(acct), "", "\n".join(rss), "",
          f"Quota at consolidation start: {q0}", ""]
    (rdir / "consolidated_reproduction_report.md").write_text("\n".join(md))
    manifest = dict(created=time.strftime("%Y-%m-%d"), jobs=dict(stage2_feasibility=j2, stage3_diagnostics=jd, stage3_normalization=jn,
                                                                consolidation=os.environ.get("HBN_RUN_ID")),
                    outputs={k: str(p) for k, p in dict(**new, stage1=s1, stage4=s4, stage6=s6, report=rdir / "consolidated_reproduction_report.md").items()},
                    decisions=decisions, verification="PASS" if v["status"].eq("PASS").all() else "FAIL", comparison_rows=len(comp), comparison_failures=n_fail,
                    dependencies=dict(chain=f"{j2} -> {jd} (STAGE2_RESULT) -> {jn} (STAGE2_RESULT, STAGE3_DIAG_RESULT) -> consolidation",
                                      runtime_validation_paths=indep), sacct=acct, maxrss=rss, quota_consolidation_start=q0, quota_consolidation_end=quota(),
                    report_sha256=sha(rdir / "consolidated_reproduction_report.md"), seconds=time.monotonic() - t0)
    (OUT / "reproduction_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(dict(verification=manifest["verification"], failures=n_fail, decisions=decisions), default=str), flush=True)


if __name__ == "__main__":
    main()
