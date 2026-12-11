#!/usr/bin/env python3
"""Frozen development-cohort production of independent W2 PSC RMS maps."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import resource
import shutil
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from scripts.preprocessing.stage_2.scripts import stage_2 as s2
from scripts.preprocessing.stage_3.emotion_aware.scripts import annotation_processing as annotations
from scripts.preprocessing.stage_3.emotion_aware.scripts import representation_utils as representations

VERSION = "w2_rms_v01"
EXPERIMENT = "emotion_production_v01"
SHARDS = 24
EMOTIONS = annotations.EMOTIONS
EXPECTED = dict(zip(EMOTIONS, [434, 436, 445, 434, 408]))
INDICES = annotations.INDICES
SHAPE = (91,109,91)
ALIGNMENT = "Nominal frame-start alignment accepted for production; exact encoding and individual playback timing unverified."
CONTROL = {
    "temporal": "Centered rectangular window with rounded complete-grid W2 Kish ESS length",
    "smooth": "Complete candidate-grid W2 time reversal before Movie censoring",
    "sensory": "Positive part of signed-HRF brightness at original candidate frame starts",
}
EXPECTED_ROLES = ["rest_psc_sd","movie_psc_sd","whole_rest","whole_movie"]
def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)



def vector_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def sha(path):
    return s2.sha256_file(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def tsv(path, records):
    temp = path.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(temp, sep="\t", index=False)
    temp.replace(path)


def load_frozen():
    opts = OPTIONS
    paths = [opts.low_annotations, opts.high_annotations, opts.accounting, opts.support,
             opts.cohort, opts.atlas, opts.timing, opts.policy, opts.stage2_manifest,
             Path(__file__), Path(annotations.__file__), Path(representations.__file__), Path(s2.__file__)]
    protected = {str(path): sha(path) for path in paths}
    source_weights, _, parts, brightness = annotations.annotations(opts.low_annotations, opts.high_annotations)
    plan = load(opts.cohort)
    require(protected[str(opts.atlas)] == plan["atlas_sha256"] and len(plan["atlas_labels"]) == 63,
            "Frozen Harvard–Oxford atlas mismatch")
    prior = pd.read_csv(opts.accounting, sep="\t").set_index("participant_id", verify_integrity=True)
    table = pd.read_csv(opts.support, sep="\t")
    detail = table.query("source == 'high' and policy == 'W2' and emotion in @EMOTIONS")
    elig = detail.pivot(index="participant_id", columns="emotion", values="eligible")
    roster = plan["development"]
    require(len(roster) == len(set(roster)) == 449
            and set(roster) == set(elig.index) == set(prior.index)
            and set(roster) == {pid for pid, row in plan["subjects"].items()
                                if row["group"] == "development" and row["eligible"]}
            and prior.status.eq("ACCOUNTED").all()
            and {e: int(elig[e].sum()) for e in EMOTIONS} == EXPECTED
            and int((elig.positive & elig.negative).sum()) == 425, "Frozen worklist mismatch")
    require(all(prior.loc[pid, "site"] == plan["subjects"][pid]["site"] for pid in roster),
            "Frozen worklist site mismatch")
    people, work = {}, []
    for index, pid in enumerate(sorted(roster)):
        require(pid and Path(pid).name == pid and pid not in {".", ".."}, "Invalid participant ID")
        folder = opts.psc_sd_root / pid
        mask = folder / "shared_mask.nii.gz"
        require(sha(mask) == plan["subjects"][pid]["shared_mask_sha256"], "Cohort shared-mask identity changed")
        people[pid] = dict(mask=str(mask), rest=str(folder / "rest_sd.nii.gz"),
                           movie=str(folder / "movie_sd.nii.gz"))
        outer, = [j for j, fold in enumerate(plan["folds"], 1) if pid in fold["valid"]]
        inner = {str(j): k for j, fold in enumerate(plan["folds"], 1)
                 for k, subfold in enumerate(fold["inner"], 1) if pid in subfold["valid"]}
        require(len(inner) == 4 and str(outer) not in inner, "Frozen inner fold membership mismatch")
        work.append(dict(participant_id=pid, shard=index % SHARDS, site=prior.loc[pid, "site"],
                         development=True, outer_fold=outer, inner_validation_folds=inner,
                         eligible={e: bool(elig.loc[pid, e]) for e in EMOTIONS}))
    atlas = np.load(opts.atlas, mmap_mode="r", allow_pickle=False)
    require(atlas.shape == (63, int(np.prod(SHAPE))) and atlas.dtype == bool, "Atlas shape or type mismatch")
    policy = s2.load_policy(opts.policy)
    policy.update(cohort_qc_table=str(opts.stage2_manifest), project_root=str(opts.project_root))
    timing = load(opts.timing)["participants"]
    require(all(sha(path) == protected[str(path)] for path in paths), "Declared inputs changed during planning")
    return dict(people=people, prior=prior, detail=detail.set_index(["participant_id", "emotion"]),
                weights=source_weights["high"], parts=parts, brightness=brightness, work=work,
                protected=protected, labels=plan["atlas_labels"], affine=np.asarray(plan["affine"]),
                parcels=[np.flatnonzero(mask) for mask in atlas], policy=policy,
                stage=pd.read_csv(opts.stage2_manifest).set_index("participant_id", verify_integrity=True),
                timing=timing)


def freeze(run,data):
    config = dict(version=VERSION,experiment=EXPERIMENT,cohort_size=len(data["work"]),
                  array_shards=SHARDS,cpus_per_task=1,reserved_minutes_per_task=25,
                  maximum_allocation_core_hours=(SHARDS+1)*25/60,
                  environment={k:version(k) for k in ("numpy","nibabel","scipy","pandas")},
                  protected=data["protected"],worklist=data["work"],alignment=ALIGNMENT,
                  w2="Validated Phase 1 positive kernel; causal convolution of 10 Hz bins over [0,200), original frame starts",
                  weights={e:vector_hash(data["weights"][e]) for e in EMOTIONS},
                  kernel_sha256=vector_hash(annotations.POSITIVE),
                  policy=data["policy"],support=annotations.SUPPORT_CRITERIA,controls=CONTROL,
                  atlas_labels=data["labels"],rest_matched_control="DEFERRED_EXTRA_4D_IO")
    with (run/".plan.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=run/"config.json"
        if target.exists():
            require(load(target)==config,"Frozen production plan changed")
        else:
            tsv(run/"production_worklist.tsv",
                [{**r,"eligible":json.dumps(r["eligible"]),"inner_validation_folds":json.dumps(r["inner_validation_folds"])}
                 for r in data["work"]])
            write_json(run/"worklist_identity.json",{"sha256":sha(run/"production_worklist.tsv")})
            write_json(target,config)
        require(sha(run/"production_worklist.tsv")==load(run/"worklist_identity.json")["sha256"],
                "Worklist identity changed")
    print("Frozen worklist",sha(run/"production_worklist.tsv"),"eligible",EXPECTED,flush=True)


@contextmanager
def participant_lock(pid):
    # Byte-range locks coordinate this participant across tasks and resumed jobs.
    bucket=int.from_bytes(hashlib.sha256(pid.encode()).digest()[:4],"little") % (2**30)
    with (OUTPUT/".writer.lock").open("a+b") as lock:
        fcntl.lockf(lock,fcntl.LOCK_EX,1,bucket)
        yield


def check_timing(pid, receipt, split_site, bold, tr):
    expected_events = [["MovieOn", 0., annotations.END], ["MovieOff", annotations.END, 0.]]
    require(receipt["decision"] == "ADMIT_NOMINAL_ZERO_SHIFT" and
            receipt["group"] == "development" and receipt["site"] == split_site and
            receipt["events"] == expected_events and receipt["nominal_tr"] == tr and
            receipt["raw_entity"] == receipt["derivative_entity"] and
            Path(receipt["derivative_bold"]) == bold and
            receipt["applied_shift_tr"] == 0, f"{pid}: nominal timing receipt contradiction")
    for key, hash_key in [("raw_event_path", "event_sha256"), ("raw_json_path", "raw_json_sha256")]:
        require(s2.sha256_file(Path(receipt[key])) == receipt[hash_key],
                f"{pid}: changed acquisition timing evidence: {key}")
    if bold.is_symlink():
        require(s2.sha256_file(bold) == receipt["derivative_identity"],
                f"{pid}: derivative annex identity changed")
    require(receipt["derivative_header"]["shape"][-1] == 250 and
            np.isclose(receipt["derivative_header"]["zooms"][-1], tr),
            f"{pid}: inconsistent frozen acquisition header")


def sources(pid,data):
    row=data["stage"].loc[pid]
    person=data["people"][pid]
    record_path=Path(person["mask"]).with_name("processing_record.json")
    record=load(record_path)
    refs={name:Path(person[name]) for name in ("mask","rest","movie")}
    identities={str(p):sha(p) for p in [record_path,*refs.values()]}
    require(record["subject"]==pid and record["status"]=="COMPLETE","Invalid archived Stage 2 receipt")
    for path in refs.values():
        require(path.parent==OPTIONS.psc_sd_root/pid and identities[str(path)]==record["output_sha256"][path.name],
                f"{pid}: baseline receipt mismatch")
    paths={condition:s2.condition_paths(row,condition,data["policy"]) for condition in ("rest","movie")}
    # Rest confounds only. The archived Rest map and actual design establish its RMS reference.
    for condition, inputs in paths.items():
        for key,path in inputs.items():
            if condition=="rest" and key!="confounds":
                continue
            identities[str(path)]=sha(path)
            require(path.is_file() and identities[str(path)]==record["provenance"]["input_sha256"][condition][key],
                    f"{pid}: frozen {condition}/{key} input changed")
    timing=data["timing"][pid]
    check_timing(pid,timing,data["prior"].loc[pid,"site"],paths["movie"]["bold"],.8)
    for k in ("raw_event_path","raw_json_path"):
        identities[timing[k]]=sha(Path(timing[k]))
    return paths,refs,record,identities


def read_nifti(path,data,dtype=None):
    image=nib.load(path)
    require(image.shape==SHAPE and np.array_equal(image.affine,data["affine"]) and
            np.allclose(image.header.get_zooms(),[2.,2.,2.]),f"Unexpected map geometry {path}")
    if dtype is not None:
        require(image.get_data_dtype()==dtype,f"Unexpected map datatype {path}")
    return image,np.asarray(image.dataobj)


def scans(pid,data,paths,record):
    result={}
    for condition in ("rest","movie"):
        conf=pd.read_csv(paths[condition]["confounds"],sep="\t")
        require(len(conf)==250 if condition=="movie" else len(conf)>=250, f"{pid}: original frame count mismatch")
        d=s2.build_censored_design(conf,data["policy"])
        _, independent=s2.independent_temporal_indices(paths[condition]["confounds"])
        keep=d["usable"]
        require(np.array_equal(INDICES[keep],independent),f"{pid}: original {condition} index discrepancy")
        require(all(d[k]==record["motion_qc"][condition][k] for k in ("rank","residual_df","n_contaminated")),
                f"{pid}: {condition} design disagrees with archive")
        result[condition]=d
    prior=json.loads(data["prior"].loc[pid,"retained_original_indices"])
    require(np.array_equal(INDICES[result["movie"]["usable"]],prior),f"{pid}: Phase 1 Movie censoring mismatch")
    return result


def compute_support(pid,data,keep):
    result={}
    for emotion in EMOTIONS:
        x=annotations.support(data["weights"][emotion],data["parts"][emotion],keep)
        old=data["detail"].loc[(pid,emotion)]
        fields=["ess","retained_mass","max_episode_share"]
        require(np.allclose([x[k] for k in fields],[old[k] for k in fields]) and
                x["episode_count"]==old.episode_count and x["eligible"]==old.eligible and
                x["reason"]==old.reason,f"{pid}/{emotion}: production eligibility differs")
        result[emotion]={**{k:float(x[k]) for k in fields},"episode_count":x["episode_count"],
                         "eligible":x["eligible"],"reason":x["reason"]}
    return result


def movie_pair(pid,data,path,mask,motion):
    image=nib.load(path)
    require(image.shape==(*SHAPE,250) and np.array_equal(image.affine,data["affine"]) and
            np.allclose(image.header.get_zooms(),[2.,2.,2.,.8]),f"{pid}: Movie acquisition geometry")
    image._dataobj=representations.CachedCandidateWindow(image.dataobj)
    keep=motion["usable"]
    means,_,bad=s2.temporal_stats(image,keep,3,250,
                                  data["policy"]["spatial_mask"]["zero_definition_absolute_bold_le"])
    require(np.isfinite(means[mask]).all() and (means[mask]>0).all() and not bad[mask].any(),
            f"{pid}: invalid Movie values within the archived mask")
    scan=s2.Condition(pid,"movie",INDICES,keep,SHAPE,image.affine,{"bold":path},motion,image,motion["q_basis"])
    return s2.Participant(pid,True,(),{"movie":scan},mask,{},{"movie":means})


def parcel_indices(data, mask):
    return representations.parcel_indices(data["parcels"], mask)


features = representations.features


def prepare(pid,data):
    paths,refs,record,identities=sources(pid,data)
    motion=scans(pid,data,paths,record)
    keep=motion["movie"]["usable"]
    support=compute_support(pid,data,keep)
    _,mask=read_nifti(refs["mask"],data)
    require(np.isin(mask,[0,1]).all() and int(mask.sum())==record["signal_quality"]["retained_voxels"],
            f"{pid}: shared mask values changed")
    mask=mask.astype(bool)
    reference_images={c:read_nifti(refs[c],data,np.dtype("float32")) for c in ("movie","rest")}
    for _,v in reference_images.values():
        require(np.isfinite(v).all() and (v[mask]>0).all() and (v[~mask]==0).all(),
                f"{pid}: invalid archived PSC-SD")
    return paths,refs,identities,motion,support,mask,reference_images


def identity(pid,data,inputs,motion,support):
    return dict(participant_id=pid,site=data["prior"].loc[pid,"site"],version=VERSION,
                source_identities=inputs,source_code_sha256=data["protected"][str(Path(__file__))],
                stage2_source_sha256=data["protected"][str(Path(s2.__file__))],
                annotation_path=str(OPTIONS.high_annotations),annotation_sha256=data["protected"][str(OPTIONS.high_annotations)],
                w2_kernel_sha256=vector_hash(annotations.POSITIVE),
                weight_sha256={e:vector_hash(data["weights"][e]) for e in EMOTIONS},
                w2_definition="W2 at 10 Hz, causal nonnegative normalized Phase 1 kernel, original frame-start sampling",
                alignment=ALIGNMENT,indices=INDICES.tolist(),
                retained={c:INDICES[m["usable"]].tolist() for c,m in motion.items()},
                nuisance_rank={c:m["rank"] for c,m in motion.items()},
                retained_count={c:int(m["usable"].sum()) for c,m in motion.items()},
                support_criteria=annotations.SUPPORT_CRITERIA,support=support)


def control_weights(data,eligible,keep):
    specs={}
    diagnostics={}
    for e in annotations.VALENCE:
        if e not in eligible:
            continue
        w=data["weights"][e]
        length=int(round(annotations.ess(w)))
        window=np.zeros_like(w)
        start=(len(w)-length)//2
        window[start:start+length]=1
        for role,values in [("temporal",window),("smooth",w[::-1]),("sensory",data["brightness"])]:
            name=f"{e}_{role}"
            wk=values[keep]
            k=annotations.ess(wk)
            diagnostics[name]=dict(eligible=k>=annotations.SPLIT_ESS,definition=CONTROL[role],
                                   sha256=vector_hash(values),ess=k,nominal_ess=annotations.ess(w[keep]),
                                   retained_fraction=float(wk.sum()/values.sum()),
                                   retained_positive_frames=int((wk>0).sum()))
            if k>=annotations.SPLIT_ESS:
                specs[name]=values
    return specs,diagnostics


def calculate(pid,data,paths,motion,support,mask,references):
    keep=motion["movie"]["usable"]
    eligible=[e for e in EMOTIONS if support[e]["eligible"]]
    controls,diagnostics=control_weights(data,eligible,keep)
    specs={"whole_movie":np.ones(len(INDICES)),**{e:data["weights"][e] for e in eligible},**controls}
    names=list(specs)
    w=np.stack([specs[name][keep] for name in names])
    norm=representations.matrix_weights(w)
    pair=movie_pair(pid,data,paths["movie"]["bold"],mask,motion["movie"])
    n=int(keep.sum())
    df=motion["movie"]["residual_df"]
    atlas=parcel_indices(data,mask)
    maps={name:np.zeros(SHAPE,np.float32) for name in names}
    movie_ref=references["movie"][1]
    max_sd_error,max_direct_error,seen=0.,0.,0
    for block in pair.residual_blocks("movie"):
        idx=block.voxel_indices
        r2=block.psc**2
        second=norm@r2
        require(np.isfinite(second).all() and (second>=0).all(),f"{pid}: invalid second moments")
        value=np.sqrt(second)
        expected=movie_ref.ravel()[idx]
        error=np.abs(value[0]*np.sqrt(n/df)-expected)
        require((error<=2*np.spacing(expected)).all(),f"{pid}: Movie PSC-SD exceeds two float32 ULPs")
        max_sd_error=max(max_sd_error,float(error.max()))
        chosen=np.unique([0,len(idx)//2,len(idx)-1])
        for j,e in enumerate(eligible,1):
            absolute_indices=INDICES[keep]
            weight=data["weights"][e][absolute_indices-3]
            direct=np.sqrt(np.sum(weight[:,None]*r2[:,chosen],axis=0,dtype=np.float64)/weight.sum())
            require(np.allclose(value[j,chosen],direct,rtol=2e-12,atol=2e-12),
                    f"{pid}/{e}: direct weighted RMS failed")
            max_direct_error=max(max_direct_error,float(np.max(np.abs(value[j,chosen]-direct))))
        for name,v in zip(names,value):
            maps[name].ravel()[idx]=v.astype(np.float32)
        seen+=len(idx)
    require(seen==int(mask.sum()),f"{pid}: incomplete Movie residual traversal")
    rest_n=int(motion["rest"]["usable"].sum())
    rest_factor=np.sqrt(motion["rest"]["residual_df"]/rest_n)
    movie_factor=np.sqrt(df/n)
    archive_movie_rms=movie_ref.astype(np.float64)*movie_factor
    require(np.all(np.abs(maps["whole_movie"][mask]-archive_movie_rms[mask])<=
                   3*np.spacing(archive_movie_rms[mask].astype(np.float32))),
            f"{pid}: converted whole Movie RMS differs beyond float32 casting tolerance")
    reference_grids={"rest_psc_sd":references["rest"][1],"movie_psc_sd":movie_ref,
                     "whole_rest":references["rest"][1].astype(np.float64)*rest_factor,
                     "whole_movie":maps["whole_movie"]}
    anatomical={name:features(grid,atlas) for name,grid in reference_grids.items()}
    anatomical.update({e:features(maps[e],atlas) for e in eligible})
    compact={name:features(maps[name],atlas) for name in controls}
    return {e:maps[e] for e in eligible},anatomical,compact,diagnostics,dict(
        status="PASS",max_psc_sd_error=max_sd_error,max_direct_rms_error=max_direct_error,
        mask_voxels=seen,rest_conversion_factor=float(rest_factor),movie_conversion_factor=float(movie_factor),
        movie_rms_from_residuals=True,rest_rms_from_archive=True)


def inspect_outputs(directory,pid,expected,data,mask,deep=True):
    m=load(directory/"metadata.json")
    require(m["identity"]==expected and m["processing_status"]=="COMPLETE" and m["qc"]["status"]=="PASS",
            f"{pid}: existing metadata is scientifically incompatible")
    expected_maps={e for e in EMOTIONS if expected["support"][e]["eligible"]}
    require(set(m["output"])==expected_maps and set(m["features"])==expected_maps|set(EXPECTED_ROLES) and
            set(m["controls"])=={k for k,v in m["control_support"].items() if v["eligible"]},
            f"{pid}: existing outputs or feature coverage differ")
    expected_files={"metadata.json"}|{f"{e}_rms.nii.gz" for e in expected_maps}
    require({p.name for p in directory.iterdir()}==expected_files,f"{pid}: unexpected participant files")
    parcel=parcel_indices(data,mask)
    for e,row in m["output"].items():
        name=f"{e}_rms.nii.gz"
        path=directory/name
        require(not path.is_symlink() and row["path"]==str(OUTPUT/pid/name) and sha(path)==row["sha256"],
                f"{pid}/{e}: output file identity mismatch")
        if deep:
            img,arr=read_nifti(path,data,np.dtype("float32"))
            require(np.isfinite(arr).all() and (arr[mask]>=0).all() and not arr[~mask].any() and
                    np.ptp(arr[mask])>0 and img.header.get_xyzt_units()[0]=="mm" and
                    nib.aff2axcodes(img.affine)==nib.aff2axcodes(data["affine"]),
                    f"{pid}/{e}: invalid map values or orientation")
            require(features(arr,parcel)==m["features"][e],f"{pid}/{e}: saved-map anatomical features differ")
    return m


def process(row,data,job):
    pid=row["participant_id"]
    with participant_lock(pid):
        paths,refs,inputs,motion,support,mask,references=prepare(pid,data)
        expected=identity(pid,data,inputs,motion,support)
        require({e:v["eligible"] for e,v in support.items()}==row["eligible"],f"{pid}: worklist eligibility differs")
        final=OUTPUT/pid
        staged=OUTPUT/f".pending-{pid}"
        if final.exists():
            require(not final.is_symlink(),f"{pid}: existing directory is a symlink")
            inspect_outputs(final,pid,expected,data,mask)
            require(not staged.exists(),f"{pid}: conflicting staged directory")
            return "VERIFIED_EXISTING"
        if staged.exists():
            require(not staged.is_symlink(),f"{pid}: staged directory is a symlink")
            if (staged/"metadata.json").exists():
                inspect_outputs(staged,pid,expected,data,mask)
                staged.rename(final)
                return "RECOVERED"
            # Only remove a recognized incomplete transaction in this version.
            allowed={f"{e}_rms.nii.gz" for e in EMOTIONS}|{"metadata.tmp"}
            require(all(p.is_file() and not p.is_symlink() and p.name in allowed for p in staged.iterdir()),
                    f"{pid}: unrecognized staged contents")
            shutil.rmtree(staged)
        images,anatomy,controls,control_support,qc=calculate(pid,data,paths,motion,support,mask,references)
        require(all(sha(Path(path))==value for path,value in inputs.items()),f"{pid}: protected source changed")
        staged.mkdir()
        output={}
        for e,array in images.items():
            name=f"{e}_rms.nii.gz"
            path=staged/name
            header=references["movie"][0].header.copy()
            header.set_data_dtype(np.float32)
            header.set_xyzt_units("mm","sec")
            header.set_slope_inter(1.,0.)
            header["descrip"]="Stage 3 W2 emotion RMS; amplitude in percent signal change"
            image=nib.Nifti1Image(array,data["affine"],header)
            nib.save(image,path)
            output[e]=dict(path=str(final/name),sha256=sha(path))
        meta=dict(identity=expected,processing_status="COMPLETE",producing_job=job,
                  shared_mask=str(refs["mask"]),reference_psc_sd={c:str(refs[c]) for c in ("rest","movie")},
                  original_movie=str(paths["movie"]["bold"]),
                  original_rest_reference=str(refs["rest"]),output=output,features=anatomy,controls=controls,
                  control_support=control_support,qc=qc,feature_definition="Frozen 63 Harvard–Oxford parcels; in-mask mean and RMS",
                  rest_matched_controls="DEFERRED_EXTRA_4D_IO")
        write_json(staged/"metadata.json",meta)
        inspect_outputs(staged,pid,expected,data,mask)
        staged.rename(final)
        return "COMPLETE"


def production(run,data,job,shard):
    require(shutil.disk_usage(ROOT).free>=5*1024**3 and os.statvfs(ROOT).f_favail>=4000,
            "Scratch headroom dropped below preflight bound")
    print("Scratch preflight", shutil.disk_usage(ROOT).free, "free bytes", os.statvfs(ROOT).f_favail, "free inodes; requested headroom 5 GiB / 4000 inodes")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    journal=run/f"shard-{shard:02}.json"
    progress=[]
    for row in data["work"]:
        if row["shard"]!=shard:
            continue
        pid=row["participant_id"]
        tick=time.monotonic()
        try:
            outcome=process(row,data,job)
            entry=dict(participant_id=pid,status=outcome,reason="")
        except OSError as exc:
            traceback.print_exc()
            entry=dict(participant_id=pid,status="FAILED",reason=str(exc))
        except Exception as exc:
            progress.append(dict(participant_id=pid,status="FAILED",reason=str(exc)))
            write_json(journal,progress)
            raise
        progress.append(entry)
        write_json(journal,progress)
        print(pid,entry,"unsupported",[e for e in EMOTIONS if not row["eligible"][e]],
              "seconds",round(time.monotonic()-tick,2),flush=True)
        require(sum(x["status"]=="FAILED" for x in progress)<2,"Repeated I/O failures on one shard")
    print("Shard finished",len(progress),"peak RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    require(all(x["status"]!="FAILED" for x in progress),"Shard contains isolated failures")


def verify_independent(data, candidates):
    result=[]
    for site in ("HBNsiteRU","HBNsiteCBIC"):
        pid=next(r["participant_id"] for r in candidates if r["site"]==site and all(r["eligible"].values()))
        paths,_,_,motion,_,mask,_=prepare(pid,data)
        design=motion["movie"]
        pair=movie_pair(pid,data,paths["movie"]["bold"],mask,design)
        outputs={e:read_nifti(OUTPUT/pid/f"{e}_rms.nii.gz",data,np.dtype("float32"))[1].ravel()
                 for e in EMOTIONS}
        maxima={e:0. for e in EMOTIONS}
        # Independently recover retained frame indices from the confounds and
        # reduce each map with explicit weighted summation, rather than BLAS.
        _,retained=s2.independent_temporal_indices(paths["movie"]["confounds"])
        for block in pair.residual_blocks("movie"):
            square=block.psc**2
            for e in EMOTIONS:
                w=data["weights"][e][retained-3]
                direct=np.sqrt(np.sum(w[:,None]*square,axis=0,dtype=np.float64)/w.sum()).astype(np.float32)
                archived=outputs[e][block.voxel_indices]
                diff=np.abs(direct.astype(float)-archived)
                require((diff<=2*np.spacing(archived)).all(),f"{pid}/{e}: independent output verification")
                maxima[e]=max(maxima[e],float(diff.max()))
        result.extend(dict(participant_id=pid,site=site,emotion=e,voxels=int(mask.sum()),
                           max_float32_error=maxima[e],status="PASS") for e in EMOTIONS)
    return result


def final_verify(run,data,job):
    start=time.monotonic()
    accumulated={}
    for shard in range(SHARDS):
        path=run/f"shard-{shard:02}.json"
        if path.is_file():
            for item in load(path):
                require(item["participant_id"] not in accumulated,"Duplicate array participant")
                accumulated[item["participant_id"]]=item
    available={e:set() for e in EMOTIONS}
    manifest,anatomical,controls,accounting,numerical,protected=[],[],[],[],[],[]
    valid=[]
    storage=0
    for row in data["work"]:
        pid=row["participant_id"]
        expected_dir=OUTPUT/pid
        action=accumulated.get(pid,dict(status="FAILED",reason="SHARD_DID_NOT_ACCOUNT_FOR_PARTICIPANT"))
        meta=None
        if expected_dir.is_dir() and action["status"]!="FAILED":
            try:
                paths,refs,inputs,motion,support,mask,reference=prepare(pid,data)
                frozen=identity(pid,data,inputs,motion,support)
                meta=inspect_outputs(expected_dir,pid,frozen,data,mask)
                parcels=parcel_indices(data,mask)
                for c in ("rest","movie"):
                    arr=reference[c][1]
                    require(features(arr,parcels)==meta["features"][f"{c}_psc_sd"],f"{pid}/{c}: PSC-SD feature check")
                    converted=arr.astype(np.float64)*meta["qc"][f"{c}_conversion_factor"]
                    fc=features(converted,parcels)
                    check=meta["features"][f"whole_{c}"]
                    require(all(a[0]==b[0] and (a[0]==0 or np.allclose(a[1:],b[1:],rtol=1e-6))
                                for a,b in zip(fc,check)),f"{pid}/{c}: converted RMS feature check")
                storage+=sum(p.stat().st_size for p in expected_dir.iterdir())
                valid.append(row)
                protected.extend(dict(participant_id=pid,path=path,expected_sha256=d,verified="PASS")
                                 for path,d in inputs.items())
                numerical.append(dict(participant_id=pid,**meta["qc"]))
            except (OSError,ValueError) as exc:
                action=dict(status="FAILED",reason=str(exc))
                meta=None
                traceback.print_exc()
        if meta is None and action["status"]!="FAILED":
            action=dict(status="FAILED",reason="MISSING_VERIFIED_PARTICIPANT_OUTPUT")
        accounting.append({**{k:row[k] for k in ("participant_id","site","outer_fold")},**action})
        for e in EMOTIONS:
            old=data["detail"].loc[(pid,e)]
            supported=bool(old.eligible)
            output=meta["output"].get(e,{}) if meta else {}
            status=action["status"] if supported else "UNSUPPORTED"
            if output:
                available[e].add(pid)
            manifest.append(dict(participant_id=pid,site=row["site"],development=True,
                outer_fold=row["outer_fold"],
                inner_validation_folds=json.dumps(row["inner_validation_folds"]),
                representation=e,version=VERSION,phase1_eligible=supported,
                production_eligible=supported if meta else None,status=status,
                reason=(action["reason"] if supported else old.reason),path=output.get("path"),
                sha256=output.get("sha256"),shared_mask=data["people"][pid]["mask"],
                shared_mask_sha256=meta["identity"]["source_identities"][meta["shared_mask"]] if meta else None,
                annotation_sha256=data["protected"][str(OPTIONS.high_annotations)],weight_sha256=vector_hash(data["weights"][e]),
                retained_frames=int(old.retained),nuisance_rank=meta["identity"]["nuisance_rank"]["movie"] if meta else None,
                ess=old.ess,retained_mass=old.retained_mass,episode_count=old.episode_count,
                dominant_episode_fraction=old.max_episode_share,qc="PASS" if output else "NOT_APPLICABLE",
                anatomy_available=bool(output),producing_job=meta["producing_job"] if output else None))
        if meta:
            for name,values in meta["features"].items():
                anatomical.extend(dict(participant_id=pid,representation=name,parcel_index=i,parcel=label,
                                       voxel_count=count,spatial_mean=mean,spatial_rms=rms,
                                       map_sha256=meta["output"].get(name,{}).get("sha256"))
                                  for i,(label,(count,mean,rms)) in enumerate(zip(data["labels"],values),1))
            for role,info in meta["control_support"].items():
                v=meta["controls"].get(role,[[None,None,None]]*len(data["labels"]))
                controls.extend(dict(participant_id=pid,representation=role,parcel_index=i,parcel=label,
                                     voxel_count=count,spatial_mean=mean,spatial_rms=rms,**info)
                                 for i,(label,(count,mean,rms)) in enumerate(zip(data["labels"],v),1))
        if len(accounting)%50==0:
            print("Final verified accounting",len(accounting),flush=True)
    current=load_frozen()
    require(current["protected"]==data["protected"],"Protected validation source identity changed")
    protected.extend(dict(participant_id="",path=p,expected_sha256=d,verified="PASS")
                     for p,d in data["protected"].items())
    for name,table in [("participant_accounting",accounting),("representation_manifest",manifest),
                       ("anatomical_features",anatomical),("control_features",controls),("numerical_qc",numerical),
                       ("protected_artifact_verification",protected)]:
        tsv(run/f"{name}.tsv",table)
    actual={e:len(available[e]) for e in EMOTIONS}
    chosen_expected={e:sum(r["eligible"][e] for r in data["work"]) for e in EMOTIONS}
    dec=Counter(x["status"] for x in manifest)
    tmp_dirs=[p.name for p in OUTPUT.glob(".pending-*")]
    expected_dirs={r["participant_id"] for r in data["work"]}
    actual_dirs={p.name for p in OUTPUT.iterdir() if p.name.startswith("sub-")}
    full=len(data["work"])==449
    require(len(manifest)==5*len(data["work"]) and len({(r["participant_id"],r["representation"]) for r in manifest})==len(manifest),
            "Incomplete or duplicate representation accounting")
    production_ok=(actual==chosen_expected and len(valid)==len(data["work"]) and not tmp_dirs and
                   (actual_dirs==expected_dirs if full else expected_dirs<=actual_dirs) and
                   not any(r["status"]=="FAILED" for r in accounting))
    independent=verify_independent(data,valid) if full and production_ok else []
    if independent:
        tsv(run/"independent_verification.tsv",independent)
    intersections=dict(positive_negative=len(available["positive"]&available["negative"]),
                       happy_anger_excited=len(available["happy"]&available["anger"]&available["excited"]),
                       all_five=len(set.intersection(*available.values())))
    summary=dict(job_id=job,verification_job=job,version=VERSION,
                 accounted=len(accounting),eligibility_expected=chosen_expected,actual=actual,
                 statuses=dict(dec),intersections=intersections,output_bytes=storage,
                 anatomical_rows=len(anatomical),control_rows=len(controls),
                 independent_checks=len(independent),participant_failures=[x for x in accounting if x["status"]=="FAILED"],
                 max_psc_sd_error=max((x["max_psc_sd_error"] for x in numerical),default=None),
                 max_direct_rms_error=max((x["max_direct_rms_error"] for x in numerical),default=None),
                 verification_runtime_seconds=time.monotonic()-start,
                 execution_status="COMPLETE" if production_ok and full else "PARTIAL",
                 pending_transactions=tmp_dirs,gpus=0)
    write_json(run/"summary.json",summary)
    report=run/"report.md"
    report.write_text(report_text(summary,data))
    write_json(run/"completion.json",dict(
        execution_status=summary["execution_status"],full_cohort_accounting="PASS" if full else "SUBSET",
        eligibility_verification="PASS",production_map_verification="PASS" if production_ok else "PARTIAL",
        anatomical_feature_verification="PASS" if production_ok else "PARTIAL",
        comparable_rms_reference_availability=len(valid),control_feature_availability=len(controls),
        protected_artifact_integrity="PASS",cleanup_status="PASS" if not tmp_dirs else "PENDING",
        scientific_alignment_limitation=ALIGNMENT,
        downstream_readiness="AVAILABLE_UNDER_NOMINAL_ALIGNMENT" if production_ok and full else "PARTIAL",
        independent_numeric_checks=len(independent),report_sha256=sha(report)))
    print("Summary",summary)
    print("Completion",run/"completion.json")
    require(production_ok,"Partial production. See manifest and participant accounting.")


def report_text(summary,data):
    counts=["| Emotion | Expected | Verified |","|---|---:|---:|"]
    counts.extend(f"| {e.capitalize()} | {summary['eligibility_expected'][e]} | {summary['actual'][e]} |"
                  for e in EMOTIONS)
    roles=summary["statuses"]
    warnings=summary["participant_failures"]
    failure_text="\n".join(f"- {r['participant_id']} · {r['reason']}" for r in warnings)
    return f"""# Stage 3 production of The Present W2 emotional RMS

**{summary['execution_status']}** for representation version `{VERSION}`, production array
`{summary['job_id']}` and verification job `{summary['verification_job']}`.
The worklist covers {summary['accounted']} frozen development participants. The worklist
preserves their fold assignments.

## Frozen methodology

The original EmoCodes source is `{OPTIONS.high_annotations}` with SHA-256
`{data['protected'][str(OPTIONS.high_annotations)]}`, supplied under CC BY-NC 4.0.
The lower-rate file and original license remain in the same read-only metadata directory.
See [EmoCodes](https://emocodes.org/datasets/) and [the published coding method](https://pmc.ncbi.nlm.nih.gov/articles/PMC9383008/).

W2 holds the 10 Hz annotations on 0.1-second left-closed bins over [0,200) s and uses the
nonnegative part of the Phase 1 double-gamma kernel normalized to unit discrete mass.
The supplied annotations were aligned and weights recomputed. Archived candidate trace equality was not tested.
Convolution is causal with zero history, at the original timeline, before applying the
participant-specific censor mask. The convolved traces are sampled at 2.4–199.2 s
(original indices 3–249). {ALIGNMENT}

Production reuses the frozen fMRIPrep 91 × 109 × 91 grid at 2 mm, original affine and
archived shared mask. The Movie BOLD window is decompressed once in memory. Stage 2
supplies the original censoring, retained mean PSC denominator and residual projection.
Framewise displacement strictly above 0.5 mm and nonsteady frames are excluded.
The nuisance design contains expanded motion, aCompCor, intercept and original-index
trend with the actual retained rank. Float64 accumulation computes sqrt(Σwr²/Σw)
for each supported map, then stores float32 PSC amplitude with zero outside the authoritative mask.

Eligibility uses Kish ESS ≥30, at least 80% retained emotional weight, at least three
contributing episodes and no episode exceeding 50% of retained weight.
Actual retained Movie indices and support were checked against Phase 1; unsupported maps
were omitted and assigned reasons.

## Availability and verification

{chr(10).join(counts)}

Decision counts are {roles}. Joint intersections are {summary['intersections']}.
The verification pass checked every available map hash, readable geometry, mask support,
finite nonnegative nonconstant values and parcel features against the saved float32 maps.
The largest absolute Movie PSC-SD reconstruction error was
{summary['max_psc_sd_error']} percentage points, subject to two float32 ULPs.
The maximum direct RMS check error was {summary['max_direct_rms_error']}.
Independent reprocessing checked {summary['independent_checks']} saved maps across both sites.
Protected source and archive identities were checked before and after production.
Recognized unfinished transactions remaining are {summary['pending_transactions']}.

{failure_text or 'No participant-specific production failures were recorded.'}

## Anatomical and control features

`anatomical_features.tsv` contains {summary['anatomical_rows']} parcel rows in 63 frozen
Harvard–Oxford parcels, with in-mask spatial mean and RMS (up to 126 values per map).
Parcel coverage is recorded and empty parcels are missing. Archived Movie and Rest PSC-SD
are reused directly. Whole-Movie RMS was computed from Movie residuals and checked against
PSC-SD × sqrt((n−rank)/n). Whole-Rest RMS uses the same conversion and verified Rest confound
metadata, with no Rest BOLD reconstruction. Neither whole-run reference was duplicated as NIfTI.

`control_features.tsv` contains {summary['control_rows']} parcel rows. For eligible broad
valences, it includes the Phase 2 centered rounded-ESS temporal window, time-reversed W2
and positive signed-HRF brightness controls. The table gives weight hashes, achieved ESS,
retained mass and compact anatomy. Support-matched Rest controls were deferred. Using Phase 2's
~13 seconds per participant for both scans, adding another 449 Rest 4D loads and projections
would add roughly 0.8–1.0 CPU core-hours at one core, plus roughly 0.3 TB of compressed
reads at about 700 MB per scan. The frozen Rest controls can be reconstructed later if needed.
No control volumes or cleaned residual volumes were retained.

Downstream loaders should use the manifest and participant metadata to locate each emotion map
and its authoritative shared mask. Preserve the original development folds and fit any scaling,
imputation or PCA inside training folds. Derive comparisons after parcel extraction when matching
the original D4 absolute Rest-to-Movie definition. For relative modulation, use whole-Movie
RMS as the denominator and treat values at or below 1e-8 PSC as missing.
The maps reflect conditioning on annotated movie content. Phase 2 found strong agreement with
original Movie PSC-SD and with temporal and sensory controls. Predictive utility and emotional
specificity remain unverified.

## Computational accounting

Verified output files occupy {summary['output_bytes']} bytes.
"""


def main():
    global OPTIONS, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("produce", "final"))
    for option in ("run", "low-annotations", "high-annotations", "cohort", "atlas", "timing",
                   "accounting", "support", "policy", "stage2-manifest", "psc-sd-root", "project-root"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).absolute())
    parser.add_argument("--shard", type=int)
    OPTIONS = parser.parse_args()
    run = OPTIONS.run
    OUTPUT = run / "maps"
    data = load_frozen()
    if OPTIONS.mode == "produce":
        require(OPTIONS.shard is None or 0 <= OPTIONS.shard < SHARDS, "Invalid production shard")
        run.mkdir(parents=True, exist_ok=True)
        freeze(run, data)
        shards = range(SHARDS) if OPTIONS.shard is None else (OPTIONS.shard,)
        for shard in shards:
            production(run, data, run.name, shard)
    else:
        require((run / "config.json").is_file(), "Missing production plan")
        freeze(run, data)
        final_verify(run, data, run.name)


if __name__ == "__main__":
    main()
