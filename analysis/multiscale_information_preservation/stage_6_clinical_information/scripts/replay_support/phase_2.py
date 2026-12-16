#!/usr/bin/env python3
"""One-job validation of five separate W2-weighted PSC residual RMS maps."""

from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import json
import os
import re
import resource
import socket
import sys
import time

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import phase_1 as p1

s2 = p1.s2
HERE, ROOT = p1.HERE, p1.ROOT
PHASE1 = Path(os.environ.get("HBN_ANNOTATION_REFERENCE", ROOT /
              "scripts/preprocessing/stage_3/emotion_aware/validation/results/annotation_feasibility_v01/8762747"))
REPORT_HASH = "c49cf0f91a20bc6de7521ce45acae692563725d2d15a323eed4625aaba2e6229"
ATLAS = p1.STAGE3 / "ISC/results/isc_production_exp/7793951/frozen/atlas.npy"
BASELINE = ROOT / "processed/variability_sd"
EXPERIMENT = os.getenv("EXPERIMENT_NAME", "representation_validation_v01")
N_SUBJECTS = int(os.getenv("N_SUBJECTS", "30"))
EMOTIONS = ["positive", "negative", "happy", "anger", "excited"]
VALENCE = EMOTIONS[:2]
INDICES = np.arange(3, 250)
FRAMES = INDICES * .8
SPLIT_ESS = 12
DOMINANT_ESS = 15
SEED = 602
EXPECTED_INPUTS = {
    p1.FILES["low"]: "800f0753aa646f2867fe2004685e0b32ee7613171d7a512e236ca3f42b8ad5d9",
    p1.FILES["high"]: "575e8239e79ddb88a21cb5bb7e31116c7c526204dee1fa8dd7a3335babd3ad2b",
    p1.LICENSE: "3b98fd38f0b172b8eabe5da468aaeecf1553433a74373249f9c8ed8c9583cc7e",
    PHASE1 / "report.md": REPORT_HASH,
    Path(s2.__file__): "9a0c72c548c2f8a4a0ca8e658d84c08814db36152feb2dd36833d7e728346e61",
}
SUPPORT_CRITERIA = dict(ess=30, mass=.8, episodes=3, maximum_episode_share=.5)
require = p1.require


def matrix_weights(weights):
    total = weights.sum(axis=1)
    require(np.isfinite(weights).all() and (weights >= 0).all() and (total > 0).all(),
            "An RMS estimator has missing, negative or zero-mass weights")
    return weights / total[:, None]


def synthetic_tests():
    r = np.array([[2., -3.], [25., 30.], [4., -1.], [200., -500.]])
    keep = np.array([0, 2])
    w = np.array([[1., 90., 1., 100.], [2., 40., 5., 60.]])[:, keep]
    z = matrix_weights(w)
    squared = z @ (r[keep]**2)
    mean = z @ r[keep]
    direct = np.array([np.average((r[keep]-m)**2, axis=0, weights=q) for m,q in zip(mean,z)])
    require(np.allclose(squared[0], np.mean(r[keep]**2, axis=0))
            and np.allclose(squared, direct+mean**2), "Uniform and gapped estimator check")
    try:
        matrix_weights(np.zeros((1, 2)))
    except ValueError:
        pass
    else:
        raise ValueError("All-zero weights were accepted")


def annotations():
    """Recompute W2 from the restored CSVs and verify archived candidate vectors."""
    archive = pd.read_csv(PHASE1/"tables/aligned_annotation_traces.tsv", sep="\t",
                          float_precision="round_trip")
    kernel = pd.read_csv(PHASE1/"tables/hrf_kernel.tsv", sep="\t", float_precision="round_trip")
    require(np.array_equal(kernel.positive, p1.POSITIVE) and
            np.array_equal(kernel.seconds, p1.LAGS), "Phase 1 W2 kernel mismatch")
    episodes_table = pd.read_csv(PHASE1/"tables/emotional_intervals.tsv", sep="\t")
    by_source, deltas, episodes, checks = {}, {}, {}, []
    for source, path in p1.FILES.items():
        raw = pd.read_csv(path).rename(columns=str.lower)
        table = archive.query("source == @source")
        require(np.array_equal(table["index"], INDICES) and np.allclose(table.seconds, FRAMES),
                "Original archived frame times mismatch")
        by_source[source] = {}
        for emotion in p1.EMOTIONS:
            values = p1.hold(raw.seconds.to_numpy(), raw[emotion].to_numpy(), p1.GRID)
            full = p1.convolve(values, kernel.positive.to_numpy())
            primary = p1.hold(p1.GRID, full, FRAMES)
            expected = table[f"W2_{emotion}"].to_numpy()
            require(np.array_equal(primary, expected), f"{source} {emotion}: Phase 1 W2 not exact")
            checks.append(dict(source=source, emotion=emotion, count=len(expected), max_error=0.))
            by_source[source][emotion] = primary
            if source == "high" and emotion in EMOTIONS:
                archived = episodes_table.query("source == @source and emotion == @emotion")
                episode_bounds = list(zip(np.rint(archived.start/p1.DT).astype(int),
                                          np.rint(archived.stop/p1.DT).astype(int)))
                require(episode_bounds == p1.intervals(values), "Archived episode definitions changed")
                parts = []
                for begin, end in episode_bounds:
                    impulse = np.zeros_like(values)
                    impulse[begin:end] = values[begin:end]
                    parts.append(p1.hold(p1.GRID, p1.convolve(impulse, p1.POSITIVE), FRAMES))
                episodes[emotion] = np.array(parts)
                require(np.allclose(episodes[emotion].sum(axis=0), primary, atol=1e-13),
                        "Episode attribution does not sum to W2")
                if emotion in VALENCE:
                    deltas[emotion] = {offset: p1.hold(p1.GRID, full, FRAMES + offset)
                                      for offset in (-.8, .8)}
    sensory = archive.query("source == 'high'").signed_brightness.to_numpy().clip(0)
    return by_source, deltas, episodes, sensory, checks


def worklist():
    people = {entry["id"]: entry for entry in p1.load(p1.MANIFEST)["participants"]}
    require(len(people) == 449, "Frozen 449-person manifest mismatch")
    prior = pd.read_csv(PHASE1/"tables/participant_accounting.tsv", sep="\t").set_index("participant_id")
    detail = pd.read_csv(PHASE1/"tables/participant_temporal_support.tsv", sep="\t")
    detail = detail.query("source == 'high' and policy == 'W2' and emotion in @EMOTIONS")
    require(set(people) == set(prior.index) == set(detail.participant_id)
            and len(detail) == 449 * len(EMOTIONS), "Phase 1 eligibility cohort mismatch")
    eligible = detail.pivot(index="participant_id", columns="emotion", values="eligible")
    require(eligible[EMOTIONS].sum().tolist() == [434,436,445,434,408], "Phase 1 support mismatch")
    # Fixed stratification per site. Engineering subjects have all five supported.
    # Two failed-policy cases/site at n=30, ~4 near-threshold cases/site, and
    # remaining all-supported cases spread across the mean-FD range.
    near = detail.assign(margin=np.minimum.reduce([
        (detail.ess-30)/30, (detail.retained_mass-.8)/.2,
        (.5-detail.max_episode_share)/.5])).groupby("participant_id").margin.min()
    members = []
    for i, site in enumerate(["HBNsiteRU", "HBNsiteCBIC"]):
        n = (N_SUBJECTS+i)//2
        ids = prior[prior.site==site].sort_values(["mean_fd","participant_id"]).index.tolist()
        passed = [pid for pid in ids if eligible.loc[pid].all()]
        failures = sorted((pid for pid in ids if not eligible.loc[pid].all()),
                          key=lambda pid: (-eligible.loc[pid].sum(), abs(near[pid]), pid))
        pilot = passed[len(passed)//2]
        unlucky = failures[:min(2, (n-1)//5)]
        threshold = sorted((pid for pid in passed if pid!=pilot), key=lambda pid: (near[pid],pid))
        threshold = threshold[:min(4, (n-1)//3)]
        candidates = [pid for pid in passed if pid!=pilot and pid not in threshold]
        n_motion = n-1-len(unlucky)-len(threshold)
        varied = [candidates[j] for j in np.linspace(0,len(candidates)-1,n_motion).round().astype(int)]
        members.append([(pilot,"engineering"), *[(p,"motion_range") for p in varied],
                        *[(p,"near_threshold") for p in threshold],
                        *[(p,"support_failure") for p in unlucky]])
    ordered = [members[0][0], members[1][0], *members[0][1:], *members[1][1:]]
    require(len(set(p for p,_ in ordered)) == len(ordered) == N_SUBJECTS, "Duplicate worklist identities")
    return people, prior, detail.set_index(["participant_id","emotion"]), ordered


def make_estimators(pid, movie_keep, rest_keep, detail, source, offsets, parts, sensory):
    movie = {"whole_movie": np.ones(len(movie_keep))}
    rest = {"whole_rest": np.ones(len(rest_keep))}
    support, status = [], []
    movie_index = np.flatnonzero(movie_keep)
    rest_index = np.flatnonzero(rest_keep)

    def record(name, emotion, weight, keep, use, reason):
        sw = weight[keep]
        support.append(dict(participant_id=pid, emotion=emotion, representation=name,
                            ess=p1.ess(sw), retained_frames=len(sw), positive_frames=int((sw>0).sum()),
                            mass_fraction=sw.sum()/weight.sum() if weight.sum() else 0.,
                            concentration=float(sw.max()/sw.sum()) if sw.sum() else None,
                            roughness=float(np.sum(np.diff(weight)**2)/max(weight@weight, 1e-10)),
                            calculated=use, reason=reason))

    for emotion in EMOTIONS:
        w = source["high"][emotion]
        part = parts[emotion]
        archived = detail.loc[(pid,emotion)]
        actual = p1.support(w,part,movie_keep)
        require(np.allclose([actual["ess"],actual["retained_mass"],actual["max_episode_share"]],
                            [archived.ess,archived.retained_mass,archived.max_episode_share])
                and actual["episode_count"] == archived.episode_count
                and actual["eligible"] == archived.eligible, f"{pid} {emotion} archived support mismatch")
        eligible = bool(archived.eligible)
        record(emotion,emotion,w,movie_keep,eligible,archived.reason)
        status.append(dict(participant_id=pid,emotion=emotion,eligible=eligible,reason=archived.reason,
                           ess=archived.ess,mass_fraction=archived.retained_mass,
                           episodes=int(archived.episode_count),dominant_episode_share=archived.max_episode_share))
        if not eligible:
            continue
        movie[emotion] = w
        # Spread source episodes by load balancing largest retained masses across
        # two sets, then assign overlapping HRF-tail frames to the stronger set.
        episode_mass = part[:,movie_index].sum(axis=1)
        groups = [[],[]]
        totals = [0.,0.]
        for j in np.argsort(-episode_mass,kind="stable"):
            group = int(totals[1] < totals[0])
            groups[group].append(j)
            totals[group] += episode_mass[j]
        a,b = [part[group].sum(axis=0) for group in groups]
        winner = a>=b
        split = [a*winner, b*~winner]
        require(not np.any((split[0]>0)&(split[1]>0)), "Split frames overlap")
        supported_split = all(p1.ess(sw[movie_index]) >= SPLIT_ESS for sw in split)
        for suffix, sw in zip(("split_a","split_b"),split):
            name = f"{emotion}_{suffix}"
            record(name,emotion,sw,movie_keep,supported_split,
                   "SUPPORTED" if supported_split else "SPLIT_ESS_LT_12")
            if supported_split:
                movie[name] = sw
        reduced = np.maximum(w-part[int(np.argmax(episode_mass))],0)
        good = p1.ess(reduced[movie_index])>=DOMINANT_ESS
        name = f"{emotion}_without_dominant"
        record(name,emotion,reduced,movie_keep,good,"SUPPORTED" if good else "REMAINING_ESS_LT_15")
        if good:
            movie[name] = reduced
        if emotion not in VALENCE:
            continue
        # Phase 1 controls: C1 centered rounded-ESS window, C3 time reversal,
        # C4 positive signed-HRF brightness, C5 reversal on original Rest indices.
        length = int(round(p1.ess(w)))
        temporal = np.zeros_like(w)
        start = (len(w)-length)//2
        temporal[start:start+length] = 1.
        alternatives = {f"{emotion}_offset_minus":offsets[emotion][-.8],
                        f"{emotion}_offset_plus":offsets[emotion][.8],
                        f"{emotion}_low_rate":source["low"][emotion],
                        f"{emotion}_temporal":temporal,
                        f"{emotion}_smooth":w[::-1],
                        f"{emotion}_sensory":sensory}
        for name, candidate in alternatives.items():
            good = p1.ess(candidate[movie_index])>=SPLIT_ESS
            record(name,emotion,candidate,movie_keep,good,"SUPPORTED" if good else "CONTROL_ESS_LT_12")
            if good:
                movie[name] = candidate
        name = f"{emotion}_rest_matched"
        good = p1.ess(w[::-1][rest_index])>=SPLIT_ESS
        record(name,emotion,w[::-1],rest_keep,good,"SUPPORTED" if good else "REST_ESS_LT_12")
        if good:
            rest[name] = w[::-1]
    return {"rest":rest,"movie":movie},support,status


class CachedCandidateWindow:
    """Read the original candidate window once, using the Stage 2 float32 dtype."""

    def __init__(self, proxy):
        self.proxy = proxy
        self.shape, self.dtype, self.ndim = proxy.shape, proxy.dtype, proxy.ndim
        self.window = None

    def __getitem__(self, index):
        if not isinstance(index, tuple) or index[-1] != slice(3, 250):
            return self.proxy[index]
        if self.window is None:
            self.window = np.asarray(self.proxy[..., 3:250], dtype=np.float32)
        if index[0] is Ellipsis:
            return self.window
        return self.window[index[:-1] + (slice(None),)]


def load_buffered_pair(pid, policy):
    # The regional temporal dynamics investigation verified this same buffer
    # adapter against the original Stage 2 residuals. All math stays in Stage 2.
    suffix = policy["input_suffixes"]["bold"]

    def load_image(path):
        image = nib.load(path)
        if str(path).endswith(suffix):
            image._dataobj = CachedCandidateWindow(image.dataobj)
        return image

    stage2_nib = s2.nib
    try:
        s2.nib = SimpleNamespace(load=load_image)
        return s2.preprocess_participant(pid, config=policy)
    finally:
        s2.nib = stage2_nib


def preprocess(pid, person, prior, detail, timeline, policy, affine, pilot, save):
    pair = load_buffered_pair(pid, policy)
    require(pair.eligible, f"{pid}: Stage 2 exclusion {pair.exclusion_reasons}")
    archived_mask = nib.load(person["mask"])
    mask = np.asarray(archived_mask.dataobj)
    require(np.array_equal(mask,pair.shared_mask) and np.array_equal(archived_mask.affine,affine),
            f"{pid}: archived shared mask or grid mismatch")
    processing = p1.load(Path(person["mask"]).with_name("processing_record.json"))
    require(pair.signal_quality == processing["signal_quality"], f"{pid}: archived mask diagnostics")
    scans = pair.conditions
    require(np.array_equal(scans["movie"].retained_indices, json.loads(prior.retained_original_indices)),
            f"{pid}: Phase 1 retained indices differ")
    estimators, support, status = make_estimators(
        pid,scans["movie"].temporal_valid,scans["rest"].temporal_valid,detail,*timeline)
    flat_ids = pair.voxel_indices
    maps, checks = {}, []
    for condition, scan in scans.items():
        expected = nib.load(person[condition])
        stored = np.asarray(expected.dataobj)
        n = len(scan.retained_indices)
        rank = scan.diagnostics["rank"]
        df = scan.diagnostics["residual_df"]
        require(stored.dtype==np.float32 and np.array_equal(expected.affine,affine)
                and np.array_equal(scan.affine,affine) and np.allclose(expected.header.get_zooms(),2.)
                and np.array_equal(scan.selected_indices,INDICES) and df==n-rank and df>0
                and stored.shape==mask.shape and np.all(stored[~pair.shared_mask]==0),
                f"{pid} {condition}: geometry, indices, rank or spatial support")
        sel, retained = s2.independent_temporal_indices(scan.paths["confounds"])
        require(np.array_equal(sel,INDICES) and np.array_equal(retained,scan.retained_indices),
                f"{pid} {condition}: independent censor mismatch")
        names = list(estimators[condition])
        w = np.array([estimators[condition][name][scan.temporal_valid] for name in names])
        norm = matrix_weights(w)
        center = [names.index(emotion) for emotion in VALENCE if emotion in names]
        data = {name:np.empty(len(flat_ids), dtype=float) for name in names}
        for j in center:
            data[f"{names[j]}_centered_sd"] = np.empty(len(flat_ids), dtype=float)
        max_sd, max_rms, max_identity, seen, numerical_voxels = 0.,0.,0.,0,0
        for block in pair.residual_blocks(condition):
            r = block.psc
            end = seen+len(block.voxel_indices)
            require(np.array_equal(flat_ids[seen:end],block.voxel_indices),
                    f"{pid} {condition}: residual voxel traversal")
            r2 = r*r
            second = norm @ r2
            require(np.isfinite(second).all() and (second>=0).all(), f"{pid}: invalid weighted second moment")
            rms = np.sqrt(second)
            for name, amplitude in zip(names,rms):
                data[name][seen:end] = amplitude
            orig = stored.ravel()[block.voxel_indices]
            restored = np.sqrt(second[0]*(n/df))
            delta = np.abs(restored-orig)
            require(np.isfinite(orig).all() and (orig>0).all()
                    and (delta<=2*np.spacing(orig)).all(), f"{pid} {condition}: archived PSC-SD >2 ULP")
            max_sd = max(max_sd,float(delta.max()))
            if pilot:
                # Compare all five approved maps across every in-mask voxel with explicit
                # float64 reduction, distinct from the matrix-multiplication implementation.
                for j in [0, *[names.index(e) for e in EMOTIONS if e in names]]:
                    direct = np.sqrt(np.sum(w[j,:,None]*r2,axis=0,dtype=np.float64)/w[j].sum())
                    error = float(np.max(abs(direct-rms[j])))
                    max_rms = max(max_rms,error)
                    require(np.allclose(direct,rms[j],rtol=2e-12,atol=2e-12), f"{pid}: direct RMS")
                numerical_voxels += r.shape[1]
            if center:
                means = norm[center] @ r
                for pos,j in enumerate(center):
                    variance = np.sum(norm[j,:,None]*(r-means[pos])**2,axis=0,dtype=np.float64)
                    error = np.abs(second[j]-variance-means[pos]**2)
                    max_identity = max(max_identity,float(error.max()))
                    require(np.allclose(second[j],variance+means[pos]**2,rtol=2e-12,atol=2e-12),
                            f"{pid}: RMS/centered SD/mean identity")
                    data[f"{names[j]}_centered_sd"][seen:end] = np.sqrt(variance)
            seen = end
        require(seen==len(flat_ids), "Incomplete residual traversal")
        maps.update(data)
        maps[f"{condition}_psc_sd"] = stored.ravel()[flat_ids].astype(float)
        checks.append(dict(participant_id=pid,condition=condition,n_retained=n,nuisance_rank=rank,
                           residual_df=df,max_psc_sd_error=max_sd,max_direct_rms_error=max_rms if pilot else None,
                           direct_rms_voxels=numerical_voxels,max_second_moment_identity_error=max_identity,
                           shared_voxels=seen,geometry="PASS",indices="PASS",map_agreement="PASS"))
    save(checks)
    return maps, flat_ids, mask.shape, support, status


def correlation(a,b):
    if len(a)<3:
        return np.nan
    a,b=a-a.mean(),b-b.mean()
    scale=np.sqrt((a@a)*(b@b))
    return float(a@b/scale) if scale>0 else np.nan


def compare_pairs(maps):
    specs = []
    for i,e in enumerate(EMOTIONS):
        specs.extend((e,b,"redundancy") for b in ["movie_psc_sd","whole_movie",*EMOTIONS[i+1:]])
        specs.extend([(f"{e}_split_a",f"{e}_split_b","reliability"),
                      (e,f"{e}_without_dominant","dominant_episode")])
        if e in VALENCE:
            specs.extend((e,f"{e}_{s}","timing") for s in ["offset_minus","offset_plus","low_rate"])
            specs.extend((e,b,"controls") for b in ["whole_movie",f"{e}_temporal",f"{e}_smooth",
                                                   f"{e}_sensory",f"{e}_rest_matched"])
            specs.append((e,f"{e}_centered_sd","centered_sd"))
    return [item for item in specs if item[0] in maps and item[1] in maps]


def features_and_pairs(pid,maps,ids,parcels):
    membership = []
    for parcel in parcels:
        pos=np.searchsorted(ids,parcel)
        hit=pos<len(ids)
        pos=pos[hit]
        membership.append(pos[ids[pos]==parcel[hit]])
    features={}
    for name,data in maps.items():
        features[name]=np.array([[np.mean(data[ix]), np.sqrt(np.mean(data[ix]**2))]
                                  if len(ix) else [np.nan,np.nan] for ix in membership])
    for a,b in [("positive","negative"),("positive","whole_rest"),("negative","whole_rest"),
                ("positive","positive_rest_matched"),("negative","negative_rest_matched"),
                ("movie_psc_sd","rest_psc_sd")]:
        if a not in features or b not in features:
            continue
        difference=features[a]-features[b]
        features[f"{a}_vs_{b}_absolute"]=abs(difference)
        if b=="negative":
            features[f"{a}_vs_{b}_signed"]=difference
    spatial=[]
    for a,b,group in compare_pairs(maps):
        left,right=maps[a],maps[b]
        spatial.append(dict(participant_id=pid,left=a,right=b,comparison=group,
                            spatial_r=correlation(left,right),left_mean=left.mean(),right_mean=right.mean(),
                            relative_mean_difference=(left.mean()-right.mean())/right.mean(),
                            relative_rmse=np.sqrt(np.mean((left-right)**2))/np.sqrt(np.mean(right**2))))
    return features, spatial, [len(ix) for ix in membership]


def representative(run,pid,maps,ids,shape):
    names=["movie_psc_sd",*EMOTIONS]
    if not all(n in maps for n in names):
        return
    mask=np.zeros(shape,dtype=bool)
    mask.ravel()[ids]=True
    slice_index=int(np.argmax(mask.sum(axis=(0,1))))
    imgs=[]
    for name in names:
        grid=np.zeros(shape,dtype=np.float32)
        grid.ravel()[ids]=maps[name]
        imgs.append(np.where(mask[:,:,slice_index], grid[:,:,slice_index], np.nan))
    vmax=float(np.nanquantile(np.stack(imgs),.99))
    fig,axes=plt.subplots(2,3,figsize=(10,8),layout="constrained")
    for ax,name,arr in zip(axes.flat,names,imgs):
        im=ax.imshow(arr.T,origin="lower",cmap="magma",vmin=0,vmax=vmax)
        ax.set_title(name.replace("_"," ").title())
        ax.set_axis_off()
    fig.colorbar(im,ax=axes,shrink=.76,label="Amplitude (% signal change)")
    fig.suptitle(f"{pid} · axial slice {slice_index} · common 99th-percentile display limit")
    fig.savefig(run/"plots"/f"representative_{pid}.png",dpi=145)
    plt.close(fig)


def participant_agreement(spatial, feature_bank, labels, save):
    rows, summary = [], []
    rng=np.random.default_rng(SEED)
    for (kind,a,b),group in spatial.groupby(["comparison","left","right"],sort=True):
        ids=group.participant_id.tolist()
        left=np.stack([feature_bank[pid][a] for pid in ids])
        right=np.stack([feature_bank[pid][b] for pid in ids])
        raw=[]
        for j,label in enumerate(labels):
            for k,stat in enumerate(["mean","rms"]):
                x,y=left[:,j,k],right[:,j,k]
                keep=np.isfinite(x)&np.isfinite(y)
                r=correlation(x[keep],y[keep])
                rho=correlation(rankdata(x[keep]),rankdata(y[keep]))
                raw.append(r)
                rows.append(dict(comparison=kind,left=a,right=b,parcel=label,statistic=stat,
                                 n=int(keep.sum()),pearson=r,spearman=rho))
        x,y=group.left_mean.to_numpy(),group.right_mean.to_numpy()
        ranks=correlation(rankdata(x),rankdata(y))
        boots=[]
        if len(ids)>=5:
            for _ in range(399):
                ix=rng.integers(0,len(ids),len(ids))
                boots.append(correlation(rankdata(x[ix]),rankdata(y[ix])))
        low,high=np.nanquantile(boots,[.025,.975]) if boots else (np.nan,np.nan)
        q=group.spatial_r
        median, q25, q75=float(q.median()),float(q.quantile(.25)),float(q.quantile(.75))
        summary.append(dict(comparison=kind,left=a,right=b,n=len(ids),
                            spatial_median=median,spatial_q25=q25,spatial_q75=q75,
                            median_feature_pearson=float(np.nanmedian(raw)),
                            amplitude_rank_spearman=ranks,rank_ci_low=low,rank_ci_high=high,
                            median_relative_difference=float(group.relative_mean_difference.median()),
                            median_relative_rmse=float(group.relative_rmse.median())))
    save("feature_pair_agreement",rows)
    save("comparison_summary",summary)
    return pd.DataFrame(summary)


def motion_site(amplitudes, table, eligibility, save):
    df=amplitudes.merge(table,on="participant_id")
    support=eligibility.rename(columns={"emotion":"representation"})
    df=df.merge(support[["participant_id","representation","ess","mass_fraction"]],
                on=["participant_id","representation"],how="left")
    result=[]
    variables=["mean_fd","retained","mask_voxels","ess","mass_fraction"]
    for name, group in df.groupby("representation"):
        for variable in variables:
            subset=group[[variable,"amplitude"]].dropna()
            rho=correlation(rankdata(subset[variable]),rankdata(subset.amplitude))
            result.append(dict(representation=name,variable=variable,n=len(subset),spearman=rho))
        for site, subset in group.groupby("site"):
            result.append(dict(representation=name,variable="site",site=site,n=len(subset),
                               median_amplitude=subset.amplitude.median(),
                               q25=subset.amplitude.quantile(.25),q75=subset.amplitude.quantile(.75)))
    save("motion_site_diagnostics",result)
    return df,pd.DataFrame(result)


def diagnostic_plots(run, spatial, amplitudes):
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    subsets=[
        ("reliability",[f"{e}_split_a" for e in EMOTIONS],None,"Disjoint episode splits"),
        ("redundancy",EMOTIONS,"movie_psc_sd","Similarity to original Movie PSC-SD"),
        ("timing",VALENCE,["offset_minus","offset_plus","low_rate"],"Nominal vs timing/source sensitivity"),
        ("controls",VALENCE,["temporal","smooth","sensory"],"Nominal vs temporal and sensory controls"),
        ("dominant_episode",EMOTIONS,None,"Dominant episode removed"),
    ]
    for ax,(kind,emotions,filter_right,title) in zip(axes.flat,subsets):
        subset=spatial[spatial.comparison==kind]
        sets,labels=[],[]
        for name in emotions:
            base=subset[subset.left==name]
            suffixes=filter_right if isinstance(filter_right,list) else [None]
            for suffix in suffixes:
                d=base if suffix is None else base[base.right==f"{name}_{suffix}"]
                if isinstance(filter_right,str):
                    d=d[d.right==filter_right]
                sets.append(d.spatial_r.dropna().to_numpy())
                labels.append(name.replace("_split_a","").capitalize()+
                              (" "+suffix.replace("offset_minus","−0.8 s").replace("offset_plus","+0.8 s")
                               .replace("low_rate","1.25 Hz") if suffix else ""))
        ax.boxplot(sets)
        ax.set(xticks=np.arange(len(labels))+1,title=title,ylabel="Within-mask spatial Pearson r")
        ax.set_xticklabels(labels,rotation=35,ha="right",fontsize=8)
    ax=axes.flat[-1]
    for name,group in amplitudes.groupby("representation"):
        if name in [*VALENCE,"movie_psc_sd","whole_movie"]:
            ax.scatter(group.mean_fd,group.amplitude,label=name,s=14,alpha=.55)
    ax.set(xlabel="Mean framewise displacement (mm)",ylabel="Mean in-mask amplitude (% PSC)",
           title="Motion and residual amplitude")
    ax.legend(fontsize=8)
    fig.savefig(run/"plots"/"representation_diagnostics.png",dpi=145)
    plt.close(fig)


def protected_snapshot(files):
    state={}
    for path in sorted(files):
        st=path.stat()
        item=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns,
                  device=st.st_dev,inode=st.st_ino,symlink_target=os.readlink(path) if path.is_symlink() else None)
        # Annex identities avoid reading large derivative BOLD payloads for hashing.
        if path.is_symlink() and re.search(r"SHA256E-s\d+--[0-9a-f]{64}",item["symlink_target"]):
            item["sha256"]=s2.sha256_file(path)
        elif st.st_size<100_000_000:
            item["sha256"]=s2.sha256_file(path)
        state[str(path)]=item
    return state


def report_text(run,summary,agreements,eligibility,motion,checks,control):
    def fmt(value,digits=3):
        return f"{value:.{digits}f}" if value is not None and np.isfinite(value) else "—"

    recommendations=summary["recommendations"]
    comparison=["| Comparison | A | B | n | Spatial r median [IQR] | Median feature r | Amplitude rank ρ [95% bootstrap interval] | Median amplitude difference |",
                "|---|---|---|---:|---|---:|---|---:|"]
    for r in agreements.itertuples():
        if r.comparison=="redundancy" and r.right not in ("movie_psc_sd","whole_movie"):
            continue
        comparison.append(f"| {r.comparison} | {r.left} | {r.right} | {r.n} | "
                          f"{fmt(r.spatial_median)} [{fmt(r.spatial_q25)}, {fmt(r.spatial_q75)}] | "
                          f"{fmt(r.median_feature_pearson)} | {fmt(r.amplitude_rank_spearman)} "
                          f"[{fmt(r.rank_ci_low)}, {fmt(r.rank_ci_high)}] | "
                          f"{fmt(r.median_relative_difference*100,1)}% |")
    verdicts=["| Emotion | Eligible / selected | Development eligibility | Recommendation |",
              "|---|---:|---:|---|"]
    motion_lines=["| Representation | Mean FD ρ | Retained count ρ | Weight fraction ρ | Kish ESS ρ | Mask voxel count ρ | RU median PSC | CBIC median PSC |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in [*EMOTIONS,"movie_psc_sd","whole_movie"]:
        group=motion[motion.representation==name]
        associations=group.set_index("variable").spearman.to_dict()
        sites=group[group.variable=="site"].set_index("site").median_amplitude.to_dict()
        motion_lines.append(f"| {name} | "+" | ".join(fmt(associations.get(v)) for v in
                            ("mean_fd","retained","mass_fraction","ess","mask_voxels"))+
                            " | "+" | ".join(fmt(sites.get(v)) for v in ("HBNsiteRU","HBNsiteCBIC"))+" |")
    for e,n in zip(EMOTIONS,[434,436,445,434,408]):
        eligible=int(eligibility.query("emotion == @e").eligible.sum())
        verdicts.append(f"| {e.capitalize()} | {eligible}/{summary['n_selected']} | {n}/449 | {recommendations[e]} |")
    control_lines=["| Valence | Comparator | n | Median comparator ESS | Median nominal ESS on same participants |",
                   "|---|---|---:|---:|---:|"]
    for e in VALENCE:
        primary=control[(control.representation==e)&control.calculated].set_index("participant_id").ess
        for label in ("temporal","smooth","sensory","rest_matched"):
            group=control[control.representation.eq(f"{e}_{label}") & control.calculated]
            control_lines.append(f"| {e} | {label} | {len(group)} | {fmt(group.ess.median(),1)} | "
                                 f"{fmt(group.participant_id.map(primary).median(),1)} |")
    artifacts=[f"- [{p.stem}]({p.relative_to(run)})" for name in ("tables","plots") for p in sorted((run/name).iterdir())]
    return f"""# HBN emotion-aware representation validation

**{summary['scientific_readiness']}**. Job `{summary['job_id']}` passed the internal two-participant
engineering gate and accounted for all {summary['n_selected']} worklist members. The worklist included
{summary['site_counts']} and was frozen from the 449-person development ledger before BOLD access.
The selection balances sites and samples the FD range, near-threshold support, and a small number of
individual eligibility failures. This stratified sample does not estimate cohort prevalence.
All analyzed inputs came from development participants. No phenotype values, predictive modeling,
reserve participants or production map writes were used.

## Numerical and geometry verification

The archived Phase 1 W2 vectors reproduced exactly for both annotation sources and all seven
emotions. The initial RU and CBIC participants passed independent censoring, shared mask and
grid checks, direct float64 weighted RMS, zero and uniform weight synthetics and original-index
censoring gaps. Direct RMS was checked in all shared voxels for five approved maps in each
engineering participant. Stage 2 reconstructed Rest and Movie residuals for all participants in
the original 2 mm grid, original affine and original shared mask. The maximum absolute deviation
from archived PSC-SD was {checks.max_psc_sd_error.max():.3g} percentage points, within two float32 ULPs.
The direct RMS error was at most {checks.max_direct_rms_error.max():.3g}. The weighted
RMS² = centered SD² + weighted mean² identity had maximum error
{checks.max_second_moment_identity_error.max():.3g} squared percentage points. Whole-run RMS uses
Σr²/n under the square root. PSC-SD is recovered in memory from RMS × sqrt(n/(n−rank)).
Direct centered-variance checks cover Positive and Negative. Their spatial and amplitude differences
below characterize the weighted mean signal component. RMS remains primary.

## Production assessments

{chr(10).join(verdicts)}

The mandatory engineering criteria passed. Promotion is conditional on acceptance of nominal timing
and on the observed behavior of each representation. The descriptive thresholds for conditional
promotion were at least half of selected participants with evaluable split reliability, median
disjoint-split spatial r ≥0.75 and amplitude rank ρ ≥0.60, and, for valences, median spatial r ≥0.90
and amplitude rank ρ ≥0.80 in the two prespecified offset comparisons. These are interpretation
rules for this validation sample. The Phase 1 eligibility rules stay in force, with ESS ≥30, retained
mass ≥80%, at least three contributing episodes and no single episode above 50%. Fear and Sad
remain deferred from Phase 1. Unsupported maps are absent from the features, with explicit reasons.

For the approved representation definition, hold the original 10 Hz annotation on left-closed,
right-open 0.1 s bins over [0,200) s. Convolve causally using the archived W2 positive kernel over
[0,32] s, normalize the kernel to unit discrete sum, and sample at original frame starts 2.4–199.2 s.
Restrict weights to the participant's original Stage 2 retained frames after convolution.
Compute sqrt(Σwr²/Σw) in float64 PSC units on the archived shared mask. Preserve affine, units and
geometry and keep emotional channels separate. The frozen atlas contributes mean and spatial RMS
in its original 63-parcel order. Empty parcels are missing. Signed and absolute Positive–Negative
and absolute emotional–Rest comparisons occur after feature extraction. The existing PSC-SD
reference and D4 absolute regional Rest-to-Movie definition stay intact. Preserve the provenance and
motion/eligibility receipt per participant if production is authorized. Comparable Rest RMS and
control maps can be reconstructed on demand for analyses that require them. Retain compact
control and Rest RMS anatomical features where these comparisons are planned.

## Reliability, redundancy and sensitivity

Episode groups are formed by greedy balancing of retained original episode mass, largest first.
Frames where HRF tails overlap go to the group with larger attributable weight. Each split has
Kish ESS ≥{SPLIT_ESS}. Dominant-episode removal subtracts its W2 contribution, requiring remaining
Kish ESS ≥{DOMINANT_ESS}. The support table records unavailable splits. Episode splits measure
within-scan sensitivity to different stimulus segments. Bootstrap intervals resample participant
pairs (399 replicates, seed {SEED}) and describe sampling uncertainty in amplitude rank correlations.
Median feature Pearson r summarizes matched parcel features across participants. Spatial similarity
describes within-mask pattern agreement, while participant-rank and feature agreement address
between-person variation. These diagnostics cannot establish predictive value.

Offset comparisons sample the unchanged full HRF trace at nominal times minus or plus 0.8 s.
The low-rate comparison uses the exact Phase 1 1.25 Hz W2 source. Stimulus encoding identity and
individual playback times remain unverified. Offset robustness supports local sensitivity only.

{chr(10).join(comparison)}

## Controls and motion

Whole-Movie RMS is the uniform control. The temporal control uses a centered contiguous window
with rounded complete-grid W2 ESS length. The smooth control reverses the original candidate W2
trace, preserving its uncensored distribution and roughness. The sensory control uses the
nonnegative component of signed-HRF brightness. Reversal on original Rest frame indices supports
a comparable RMS contrast without assigning emotional meaning to Rest. The remaining differences
in retained ESS and shape reflect individual censoring. The sensory control is a compact single
comparison. Temporal or sensory similarities are descriptive and do not demonstrate emotional
specificity.

{chr(10).join(control_lines)}

{chr(10).join(motion_lines)}

FD, record length, mask and site associations are descriptive in a stratified sample. Parcel-level
within-site and motion estimates are unstable at this scale. The original motion policy remains in force.

## Integrity and computational accounting

The Phase 1 report and artifacts, Stage 2 source and policy, exact archived mask/PSC-SD receipts,
atlas, frozen manifests, and accessed derivative data identities passed pre/post checks.
The original annotation files match the supplied SHA-256 values after relocation. Historical Phase 1
results remain byte-identical. The job used {summary['cpus']} CPU cores and zero GPUs. Runtime through
validation was {summary['runtime_seconds']:.1f} s, with peak process RSS
{summary['peak_rss_mib']:.1f} MiB. The maximum wall-time reservation was 35 minutes, for
{summary['maximum_cpu_core_hours']:.3f} CPU core-hours. Computed maps existed as in-memory arrays
only. Retained plots show actual representative maps under a common amplitude display scale.
Phase 3 requires separate approval.

## Artifacts

{chr(10).join(artifacts)}
"""


def main():
    start=time.monotonic()
    job=os.getenv("SLURM_JOB_ID","")
    cpus=int(os.getenv("SLURM_CPUS_PER_TASK","0"))
    require(re.fullmatch(r"[0-9]+",job) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",EXPERIMENT),
            "A numerical Slurm job ID and a valid experiment name are required")
    require(2 <= N_SUBJECTS <= 60 and 0 < cpus <= 2,"Unsupported validation cohort or CPU allocation")
    run=HERE/"results"/EXPERIMENT/job
    completion=dict(computational_status="FAILED",engineering_status="UNVERIFIED",
                    scientific_readiness="UNVERIFIED",protected_artifacts="UNVERIFIED",job_id=job)
    print(datetime.now(timezone.utc).isoformat(),os.getenv("SLURM_JOB_NAME"),job,run,N_SUBJECTS)
    try:
        for name in ("tables","plots"):
            (run/name).mkdir()

        def save(name,records):
            pd.DataFrame(records).to_csv(run/"tables"/f"{name}.tsv",sep="\t",index=False)

        for path,expected in EXPECTED_INPUTS.items():
            require(s2.sha256_file(path)==expected,f"Unexpected frozen input digest {path}")
        phase1=p1.load(PHASE1/"completion.json")
        require(phase1["report_sha256"]==REPORT_HASH and phase1["computational_status"]=="PASS"
                and phase1["scientific_readiness"]=="CONDITIONALLY_READY_FOR_PHASE_2",
                "Phase 1 completion receipt mismatch")
        people,prior,detail,ordered=worklist()
        work=pd.DataFrame([dict(order=i,participant_id=pid,selection=kind,site=prior.loc[pid,"site"],
                                mean_fd=prior.loc[pid,"mean_fd"],
                                supported_emotions=int(detail.loc[pid].eligible.sum()))
                           for i,(pid,kind) in enumerate(ordered,1)])
        save("worklist",work)
        print("Frozen worklist",work.to_dict("records"))
        policy=s2.load_policy()
        frozen_stage=pd.read_csv(s2.MANIFEST).set_index("participant_id")
        timing=p1.load(p1.TIMING)["participants"]
        plan_path=ATLAS.with_name("plan.json")
        plan=p1.load(plan_path)
        manifest=p1.load(p1.MANIFEST)
        require(s2.sha256_file(ATLAS)==plan["atlas_sha256"]
                and s2.sha256_file(plan_path)==manifest["source_plan_sha256"],"Frozen atlas digest mismatch")
        affine=np.array(plan["affine"])
        labels=plan["atlas_labels"]
        require(np.array_equal(affine,manifest["affine"]) and len(set(labels))==len(labels)==63,
                "Frozen anatomical atlas geometry/order")
        atlas=np.load(ATLAS,mmap_mode="r",allow_pickle=False)
        require(atlas.shape in [(63,91,109,91),(63,91*109*91)],"Unexpected atlas shape")
        parcels=[np.flatnonzero(parcel) for parcel in atlas]
        files={*EXPECTED_INPUTS,ATLAS,plan_path,p1.MANIFEST,p1.SPLIT,p1.TIMING,p1.ISC,
               *s2.FROZEN,Path(p1.__file__),Path(__file__),HERE/"phase_2.slurm",
               *(p for p in PHASE1.rglob("*") if p.is_file())}
        for pid,_ in ordered:
            entry=people[pid]
            record_path=Path(entry["mask"]).with_name("processing_record.json")
            record=p1.load(record_path)
            files.add(record_path)
            for key in ("mask","rest","movie"):
                path=Path(entry[key])
                require(path.parent==BASELINE/pid and
                        s2.sha256_file(path)==record["output_sha256"][path.name],f"{pid} {key} identity")
                files.add(path)
            for condition in s2.CONDITIONS:
                paths=s2.condition_paths(frozen_stage.loc[pid],condition,policy)
                for key,path in paths.items():
                    files.add(path)
                    if path.is_symlink() or path.stat().st_size<100_000_000:
                        require(s2.sha256_file(path)==record["provenance"]["input_sha256"][condition][key],
                                f"{pid} {condition} {key} identity")
            p1.check_timing(pid,timing[pid],prior.loc[pid,"site"],
                            ROOT/frozen_stage.loc[pid,"movie_bold_path"],.8)
            files.update(Path(timing[pid][k]) for k in ("raw_event_path","raw_json_path"))
        before=protected_snapshot(files)
        p1.write_json(run/"config.json",dict(job_id=job,job_name=os.getenv("SLURM_JOB_NAME"),
                     experiment=EXPERIMENT,cpus=cpus,n_subjects=N_SUBJECTS,hostname=socket.gethostname(),
                     python=sys.executable,versions={k:p1.version(k) for k in ("numpy","pandas","scipy","nibabel","matplotlib")},
                     stage2_window=policy["selected_window"],support_criteria=SUPPORT_CRITERIA,
                     candidate_bold_window="memory-only float32 buffer, decompressed once per scan",
                     split_ess=SPLIT_ESS,dominant_removal_ess=DOMINANT_ESS,bootstrap_seed=SEED,
                     designs_frozen_before_bold=True,phase_1_report_sha256=REPORT_HASH,
                     protected_inputs=before))
        synthetic_tests()
        by_source,offsets,parts,sensory,annotation_checks=annotations()
        save("annotation_exact_check",annotation_checks)
        print("Synthetic and 14 exact Phase 1 annotation checks PASS")
        accounting_rows, numerical, support, status, spatial=[],[],[],[],[]
        feature_rows, feature_bank, amplitude_rows=[],{},[]
        started=time.monotonic()
        for i,(pid,kind) in enumerate(ordered,1):
            tick=time.monotonic()
            accounting_rows.append(dict(participant_id=pid,site=prior.loc[pid,"site"],status="STARTED",
                                        selection=kind,mean_fd=prior.loc[pid,"mean_fd"]))
            save("participant_accounting",accounting_rows)
            maps,ids,shape,person_support,person_status=preprocess(
                pid,people[pid],prior.loc[pid],detail,(by_source,offsets,parts,sensory),policy,
                affine,i<=2,numerical.extend)
            support.extend(person_support)
            status.extend(person_status)
            features,pairs,counts=features_and_pairs(pid,maps,ids,parcels)
            spatial.extend(pairs)
            feature_bank[pid]=features
            feature_rows.extend(dict(participant_id=pid,representation=name,parcel_index=j,
                                     parcel=labels[j],valid_voxels=counts[j],spatial_mean=values[j,0],
                                     spatial_rms=values[j,1]) for name,values in features.items() for j in range(63))
            for name in [*EMOTIONS,"movie_psc_sd","whole_movie"]:
                if name in maps:
                    amplitude_rows.append(dict(participant_id=pid,representation=name,amplitude=maps[name].mean()))
            if i<=2:
                representative(run,pid,maps,ids,shape)
            accounting_rows[-1].update(status="ACCOUNTED",retained=int(prior.loc[pid,"retained"]),
                                       mask_voxels=len(ids),eligible_maps=sum(s["eligible"] for s in person_status),
                                       processing_seconds=time.monotonic()-tick)
            save("numerical_verification",numerical)
            save("participant_accounting",accounting_rows)
            del maps,features
            print(f"{i}/{N_SUBJECTS} {pid} {prior.loc[pid,'site']} {accounting_rows[-1]}",flush=True)
            if i==2:
                require(all(r["direct_rms_voxels"]>0 for r in numerical) and
                        all(row["eligible_maps"]==5 for row in accounting_rows), "Engineering gate incomplete")
                projected=(time.monotonic()-start)+(time.monotonic()-started)*(N_SUBJECTS-2)*.75
                require(projected<35*60, "Projected allocation exceeds 35-minute limit")
                completion.update(engineering_status="PASS",projected_full_seconds=projected)
                print(f"Internal two-participant engineering gate PASS. Projected runtime {projected:.1f} s")
        require(len(accounting_rows)==N_SUBJECTS and len(status)==N_SUBJECTS*len(EMOTIONS),
                "Incomplete representation accounting")
        table=pd.DataFrame(accounting_rows)
        eligibility=pd.DataFrame(status)
        spatial=pd.DataFrame(spatial)
        control=pd.DataFrame(support)
        save("anatomical_features",feature_rows)
        save("eligibility",eligibility)
        save("weight_support",control)
        save("spatial_comparisons",spatial)
        agreements=participant_agreement(spatial,feature_bank,labels,save)
        motions,motion=motion_site(pd.DataFrame(amplitude_rows),table,eligibility,save)
        save("mean_amplitudes",motions)
        diagnostic_plots(run,spatial,motions)
        recommendations={}
        reasons={}
        for e in EMOTIONS:
            split=agreements[(agreements.comparison=="reliability")&(agreements.left==f"{e}_split_a")]
            offsets_agr=agreements[(agreements.comparison=="timing")&(agreements.left==e)&
                                   agreements.right.isin([f"{e}_offset_minus",f"{e}_offset_plus"])]
            reliable=(len(split)==1 and split.n.iloc[0]>=N_SUBJECTS/2 and
                      split.spatial_median.iloc[0]>=.75 and split.amplitude_rank_spearman.iloc[0]>=.60)
            robust=(e not in VALENCE or (len(offsets_agr)==2 and
                     (offsets_agr.spatial_median>=.90).all() and
                     (offsets_agr.amplitude_rank_spearman>=.80).all()))
            if reliable and robust:
                recommendations[e]="CONDITIONALLY_RECOMMENDED"
                reasons[e]="Nominal alignment requires explicit acceptance"
            else:
                recommendations[e]="DEFERRED"
                reasons[e]="Descriptive split stability criterion not met" if not reliable else "Offset criterion not met"
        save("production_recommendations",[dict(emotion=e,recommendation=recommendations[e],reason=reasons[e])
                                          for e in EMOTIONS])
        require(protected_snapshot(files)==before, "Protected input identity changed")
        require(not (ROOT/"processed/emotion_aware").exists(), "Unexpected permanent emotion maps")
        summary=dict(job_id=job,experiment=EXPERIMENT,n_selected=N_SUBJECTS,n_processed=len(table),
                     site_counts={k:int(v) for k,v in table.site.value_counts().items()},
                     n_all_five=int(table.eligible_maps.eq(5).sum()),
                     n_emotion_eligible={k:int(v) for k,v in eligibility.groupby("emotion").eligible.sum().items()},
                     recommendations=recommendations, recommendation_reasons=reasons,
                     scientific_readiness=("CONDITIONALLY_READY_FOR_PRODUCTION" if any(
                         v=="CONDITIONALLY_RECOMMENDED" for v in recommendations.values())
                         else "NOT_READY_FOR_PRODUCTION"),
                     runtime_seconds=time.monotonic()-start,cpus=cpus,gpus=0,
                     peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                     maximum_cpu_core_hours=cpus*35/60)
        p1.write_json(run/"summary.json",summary)
        report=run/"report.md"
        report.write_text(report_text(run,summary,agreements,eligibility,motion,pd.DataFrame(numerical),control))
        require(len(list((run/"plots").glob("*.png")))==3 and all(
            p.stat().st_size for p in run.rglob("*") if p.is_file()),"Missing or empty output")
        completion.update(computational_status="PASS",protected_artifacts="PASS",
                          participant_accounting="PASS",phase_1_w2_exact="PASS",
                          geometry_and_psc_sd="PASS",scientific_readiness=summary["scientific_readiness"],
                          recommendations=recommendations,n_processed=len(table),
                          report_sha256=s2.sha256_file(report))
        p1.write_json(run/"completion.json",completion)
        print("Summary",summary)
        print("PASS",run/"completion.json")
    except BaseException as exc:
        completion["error"]=str(exc)
        p1.write_json(run/"completion.json",completion)
        raise


if __name__=="__main__":
    main()

# Bash submission on Fir. Engineering verification runs within this same job.
# ROOT=/scratch/taosif/HBN_FMRI
# EXP=representation_validation_v01
# sbatch --parsable --account=def-cevacu_cpu --partition=cpubase_bycore_b2 --job-name=emotion_phase2 --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP",N_SUBJECTS=30 "$ROOT/scripts/preprocessing/stage_3/emotion_aware/validation/phase_2.slurm"
