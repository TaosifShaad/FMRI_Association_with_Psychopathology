#!/usr/bin/env python3
"""Build the synthetic sample: synthetic Rest/Movie BOLD -> PSC-SD -> spatial representations.

Every value in sample_data/ is synthetic. No participant data are read. The script
1. writes a seeded synthetic participant ("sample-01") in fMRIPrep layout to a work directory: two 4D BOLD runs
   (91 x 109 x 91 x 250, TR 0.8 s, MNI152NLin6Asym 2 mm grid), brain masks and confounds TSVs, plus a one-row
   eligibility table;
2. runs the public PSC-SD writer (scripts/preprocessing/stage_3/variability_sd) with the production motion policy;
3. derives G2-G12, D4/D6/D8, F and M with the Stage 5B derive() function and the Stage 2A mask-aware Gaussian;
4. computes the A4 regional mean/RMS features with the Stage 5A loader and the C-order atlas rows;
5. writes the outputs and a checksum manifest to sample_data/.

With --psc-sd-dir, steps 1-2 are skipped and the representations are derived from an existing PSC-SD writer output
directory (rest_sd.nii.gz, movie_sd.nii.gz, shared_mask.nii.gz) instead. That mode is for authorized users' own HBN
data: it refuses to write inside sample_data/, and its outputs must stay local.

The synthetic 4D inputs (about 1 GB uncompressed per run) stay in the work directory and are not part of the repository.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "sample_data"
ANALYSIS = REPO / "analysis/multiscale_information_preservation"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ANALYSIS / "shared"))
sys.path.insert(0, str(ANALYSIS / "stage_5_condition_information/scripts"))
sys.path.insert(0, str(ANALYSIS / "stage_2_reliability/scripts"))

SUBJECT = "sample-01"
SHAPE, N_FRAMES, TR = (91, 109, 91), 250, 0.8
AFFINE = np.array([[2., 0, 0, -90], [0, 2., 0, -126], [0, 0, 2., -72], [0, 0, 0, 1]])  # MNI152NLin6Asym res-2 grid
POLICY = REPO / "config/preprocessing_motion_policy_v02.json"
MOTION = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")
CENSORED = {"rest": (60, 61, 140, 200), "movie": (90, 170, 171)}   # frames with FD > 0.5 mm (inside the window [3, 250))
NONSTEADY = (0, 1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def smooth_field(rng, fwhm_mm):
    sigma = fwhm_mm / np.sqrt(8 * np.log(2)) / 2.0
    f = ndimage.gaussian_filter(rng.standard_normal(SHAPE), sigma)
    return f / f.std()


def brain_mask():
    """Synthetic ellipsoidal 'brain' on the template grid (not an anatomical mask)."""
    ijk = np.indices(SHAPE).reshape(3, -1)
    xyz = AFFINE[:3, :3] @ ijk + AFFINE[:3, 3:]
    c, r = np.array([[0.], [-18.], [16.]]), np.array([[60.], [76.], [54.]])
    return (((xyz - c) / r) ** 2).sum(0).reshape(SHAPE) <= 1.0


def variability_fields(rng, mask):
    """Target temporal SD (percent signal change) for Rest and Movie, with broad, intermediate and fine structure."""
    ijk = np.indices(SHAPE).astype(float)
    y = AFFINE[1, 1] * ijk[1] + AFFINE[1, 3]
    z = AFFINE[2, 2] * ijk[2] + AFFINE[2, 3]
    broad = 0.25 * (z + 20) / 60
    middle = 0.12 * smooth_field(rng, 12.0)
    fine = 0.06 * smooth_field(rng, 3.0)
    rest = np.clip(0.55 + broad + middle + fine, 0.15, None)
    posterior = np.clip((-60 - y) / 40, 0, 1)            # occipital gradient: higher variability during the movie
    movie = np.clip(rest + 0.25 * posterior + 0.04 * smooth_field(rng, 6.0) - 0.05, 0.15, None)
    return np.where(mask, rest, 0), np.where(mask, movie, 0)


def confounds(rng, condition):
    n = N_FRAMES
    walk = np.cumsum(rng.normal(0, 0.01, (n, 6)), axis=0)
    walk -= walk.mean(0)
    d = pd.DataFrame(walk, columns=MOTION)
    for m in MOTION:
        d[m + "_derivative1"] = d[m].diff()
        d[m + "_power2"] = d[m] ** 2
        d[m + "_derivative1_power2"] = d[m + "_derivative1"] ** 2
    t = np.arange(n) * TR
    for k in range(5):
        d[f"a_comp_cor_{k:02d}"] = np.sin(2 * np.pi * (0.01 + 0.012 * k) * t + rng.uniform(0, 2 * np.pi)) \
            + 0.3 * rng.standard_normal(n)
    fd = np.abs(rng.normal(0.12, 0.04, n))
    fd[list(CENSORED[condition])] = 0.8
    fd[0] = np.nan
    d["framewise_displacement"] = fd
    d["dvars"] = np.abs(rng.normal(20, 2, n))
    d["std_dvars"] = np.abs(rng.normal(1.0, 0.1, n))
    d.loc[0, ["dvars", "std_dvars"]] = np.nan
    d["non_steady_state_outlier00"] = 0
    d.loc[list(NONSTEADY), "non_steady_state_outlier00"] = 1
    return d


def write_bold(path, rng, sd_map, mask, conf, baseline, condition):
    """BOLD = baseline * (1 + (sd * e + nuisance + drift + censored spikes) / 100) inside the mask, 0 outside."""
    idx = np.flatnonzero(mask.ravel(order="F"))        # Fortran order, matching the on-disk NIfTI layout below
    nv = idx.size
    nuis = conf[list(MOTION) + [f"a_comp_cor_{k:02d}" for k in range(5)]].to_numpy(float)
    nuis = (nuis - nuis.mean(0)) / nuis.std(0)
    weights = 0.15 * rng.standard_normal((nuis.shape[1], nv))
    drift = np.outer(np.linspace(-1, 1, N_FRAMES), 0.3 * rng.standard_normal(nv))
    spikes = np.zeros(N_FRAMES)
    spikes[list(CENSORED[condition])] = 3.0
    spikes[list(NONSTEADY)] = 8.0
    psc = sd_map.ravel(order="F")[idx] * rng.standard_normal((N_FRAMES, nv)) + nuis @ weights + drift + spikes[:, None]
    data = np.memmap(path.with_suffix(".tmp"), dtype=np.float32, mode="w+", shape=SHAPE + (N_FRAMES,), order="F")
    flat = data.reshape(-1, N_FRAMES, order="F")
    flat[idx, :] = (baseline.ravel(order="F")[idx][None, :] * (1 + psc / 100)).T.astype(np.float32)
    img = nib.Nifti1Image(data, AFFINE)
    img.header.set_xyzt_units("mm", "sec")
    img.header.set_zooms((2., 2., 2., TR))
    img.header.set_qform(AFFINE, 4)
    img.header.set_sform(AFFINE, 4)
    nib.save(img, path)
    del data, flat
    path.with_suffix(".tmp").unlink()


def make_inputs(work, seed):
    rng = np.random.default_rng(seed)
    mask = brain_mask()
    rest_sd, movie_sd = variability_fields(rng, mask)
    baseline = np.where(mask, 900 + 150 * smooth_field(rng, 20.0), 0)
    func = work / SUBJECT / "func"
    func.mkdir(parents=True, exist_ok=True)
    rows = dict(participant_id=SUBJECT, censoring_paired_eligible=True, paired_exclusion_reasons="")
    for condition, task, sd_map, scale in (("rest", "task-rest_run-1", rest_sd, 1.0), ("movie", "task-movieTP", movie_sd, 0.97)):
        prefix = f"{SUBJECT}_{task}"
        conf = confounds(rng, condition)
        conf.to_csv(func / f"{prefix}_desc-confounds_timeseries.tsv", sep="\t", index=False, na_rep="n/a")
        m = nib.Nifti1Image(mask.astype(np.uint8), AFFINE)
        m.header.set_qform(AFFINE, 4)
        m.header.set_sform(AFFINE, 4)
        nib.save(m, func / f"{prefix}_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz")
        write_bold(func / f"{prefix}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz", rng, sd_map, mask, conf,
                   baseline * scale, condition)
        rows[f"{condition}_confounds_path"] = f"{SUBJECT}/func/{prefix}_desc-confounds_timeseries.tsv"
    manifest = work / "eligibility.csv"
    pd.DataFrame([rows]).to_csv(manifest, index=False)
    return manifest, dict(rest=rest_sd, movie=movie_sd, mask=mask)


def save(values, affine, path, dtype=np.float32):
    img = nib.Nifti1Image(np.asarray(values, dtype=dtype), affine)
    img.header.set_xyzt_units("mm")
    img.header.set_qform(affine, 4)
    img.header.set_sform(affine, 4)
    img.set_data_dtype(dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=REPO / "local/sample_work", help="directory for the synthetic 4D inputs")
    ap.add_argument("--output", type=Path, default=REPO / "sample_data", help="sample directory to write")
    ap.add_argument("--atlas", type=Path, help="ordered 63-region atlas.npy from cohort preparation (default: HBN_ATLAS)")
    ap.add_argument("--atlas-plan", type=Path, help="plan.json that records the atlas checksum (default: HBN_ATLAS_PLAN)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--psc-sd-dir", type=Path,
                    help="existing PSC-SD writer output for one participant; skips the synthetic inputs and PSC-SD steps")
    a = ap.parse_args()
    if a.psc_sd_dir and (a.output.resolve() == SAMPLE or SAMPLE in a.output.resolve().parents):
        raise SystemExit("--psc-sd-dir output must not be written inside sample_data/; use a local/ directory")
    if a.atlas:
        os.environ["HBN_ATLAS"] = str(a.atlas.resolve())
    if a.atlas_plan:
        os.environ["HBN_ATLAS_PLAN"] = str(a.atlas_plan.resolve())
    os.environ.setdefault("SMOKE", "0")
    from scripts.preprocessing.stage_3.variability_sd.scripts import variability_sd  # noqa: E402
    import atlas_indexing as ai  # noqa: E402
    import condition_information as ci  # noqa: E402
    import multiscale_condition_information as msi  # noqa: E402

    out = a.output.resolve()
    if a.psc_sd_dir:
        pdir, record, truth = a.psc_sd_dir.resolve(), None, None
    else:
        work = a.work.resolve()
        work.mkdir(parents=True, exist_ok=True)
        manifest, truth = make_inputs(work, a.seed)
        # 1. PSC-SD with the public writer (frozen Stage 2 censoring, nuisance model, shared mask and estimator)
        record = variability_sd.produce(SUBJECT, POLICY, manifest, work / "psc_sd", project_root=work)
        pdir = work / "psc_sd" / SUBJECT
    for src, dst in (("rest_sd.nii.gz", "psc_sd/rest_psc_sd.nii.gz"), ("movie_sd.nii.gz", "psc_sd/movie_psc_sd.nii.gz"),
                     ("shared_mask.nii.gz", "psc_sd/shared_mask.nii.gz")):
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        (out / dst).write_bytes((pdir / src).read_bytes())
    mimg = nib.load(pdir / "shared_mask.nii.gz")
    mask = np.asarray(mimg.dataobj) > 0
    rest = np.asarray(nib.load(pdir / "rest_sd.nii.gz").dataobj, dtype=np.float32)
    movie = np.asarray(nib.load(pdir / "movie_sd.nii.gz").dataobj, dtype=np.float32)
    affine = mimg.affine

    # 2. spatial representations with the Stage 5B derive() (Stage 2A mask-aware Gaussian; float64 arithmetic)
    rep, C, valid, G = msi.derive(rest, movie, mask)
    save(C.astype(np.uint8), affine, out / "gaussian/common_support.nii.gz", np.uint8)
    for c, cond in enumerate(("rest", "movie")):
        for g in msi.FWHMS:
            save(rep[g][c], affine, out / f"gaussian/{cond}_{g}.nii.gz")
        for comp in ("F", "M"):
            save(rep[comp][c], affine, out / f"components/{cond}_{comp}.nii.gz")
        for d, (s, _) in msi.DOWN.items():
            save(rep[d][c], affine @ np.diag([s, s, s, 1.]), out / f"downsampled/{cond}_{d}.nii.gz")
    save(rep["G0"][1] - rep["G0"][0], affine, out / "difference/movie_minus_rest_G0.nii.gz")

    # 3. A4 regional features with the Stage 5A loader and atlas rows in the loader's (Fortran) voxel order
    atlas, labels, plan_affine, _ = ai.load_atlas(verify=True)
    if not np.allclose(plan_affine, affine):
        raise SystemExit("atlas grid differs from the PSC-SD grid")
    ci.PROD = pdir.parent
    ci.w_init(ai.region_indices(atlas, "F"), atlas.sum(1).astype(float), affine)
    out_sha = {n: ci.load_nii(pdir / n)[1] for n in ("rest_sd.nii.gz", "movie_sd.nii.gz", "shared_mask.nii.gz")}
    res = ci.w_load((pdir.name, out_sha))
    if "error" in res or not all(res["flags"].values()):
        raise SystemExit(f"Stage 5A loader checks failed: {res.get('error', res['flags'])}")
    rows = []
    for r, lab in enumerate(labels):
        n_vox = int(np.count_nonzero(mask.ravel(order="C")[atlas[r]]))
        rows.append(dict(region_index=r + 1, region=lab, region_voxels=int(atlas[r].sum()), voxels_in_shared_mask=n_vox,
                         eligible=bool(np.isfinite(res["rest_region"][r])),
                         rest_mean=res["rest_region"][r], rest_rms=res["rest_region"][63 + r],
                         movie_mean=res["movie_region"][r], movie_rms=res["movie_region"][63 + r]))
    (out / "atlas").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "atlas/A4_regional_features.tsv", sep="\t", index=False, float_format="%.6g")

    # 4. manifest: shapes, spacing and checksums of every published file; agreement with the synthetic target
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in (".gz", ".tsv") and "scripts" not in p.parts:
            row = dict(path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha(p))
            if p.name.endswith(".nii.gz"):
                im = nib.load(p)
                row.update(shape="x".join(map(str, im.shape)), voxel_mm="x".join(f"{z:g}" for z in im.header.get_zooms()[:3]),
                           dtype=str(im.get_data_dtype()))
            files.append(row)
    m = mask
    if truth is None:
        summary = dict(description="Derived from user-supplied PSC-SD maps. Keep local unless data-use terms allow sharing.",
                       grid=dict(shape=list(mask.shape), affine=affine.tolist()))
    else:
        summary = dict(
            description="Synthetic example. Not participant data and not representative of the HBN cohort.",
            seed=a.seed, subject_label=SUBJECT, grid=dict(shape=list(SHAPE), affine=affine.tolist(), space="MNI152NLin6Asym res-2 grid"),
            frames=N_FRAMES, tr_seconds=TR, policy=str(POLICY.relative_to(REPO)), policy_sha256=sha(POLICY),
            motion_qc={k: {x: v[x] for x in ("n_contaminated", "rank", "residual_df")} for k, v in record["motion_qc"].items()})
    summary.update(
        shared_mask_voxels=int(m.sum()), common_support_voxels=int(C.sum()))
    if truth is not None:
        summary.update(recovery=dict(rest_pearson_vs_target=float(np.corrcoef(rest[m], truth["rest"][m])[0, 1]),
                      movie_pearson_vs_target=float(np.corrcoef(movie[m], truth["movie"][m])[0, 1]),
                      rest_median_ratio_to_target=float(np.median(rest[m] / truth["rest"][m])),
                      movie_median_ratio_to_target=float(np.median(movie[m] / truth["movie"][m]))))
    summary.update(
        decomposition_max_abs_error=float(max(np.nanmax(np.abs(rep["G0m"][c] - (rep["F"][c] + rep["M"][c] + rep["G8"][c])))
                                              for c in (0, 1))),
        a4_eligible_regions=int(sum(r["eligible"] for r in rows)),
        atlas=dict(source="FSL HarvardOxford cort/sub maxprob-thr25-2mm, 48 + 15 labels, ordered as in cohort preparation",
                   atlas_sha256=sha(ai.ATLAS)),
        files=files)
    (out / "sample_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("motion_qc", "shared_mask_voxels", "common_support_voxels", "recovery",
                                              "decomposition_max_abs_error", "a4_eligible_regions") if k in summary}, indent=2))


if __name__ == "__main__":
    main()
