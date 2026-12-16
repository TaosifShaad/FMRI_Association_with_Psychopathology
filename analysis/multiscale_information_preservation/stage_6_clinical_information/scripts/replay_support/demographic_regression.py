#!/usr/bin/env python3
"""Demographic and imaging Ridge comparisons on frozen development rosters."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.linalg import svd
from sklearn.linear_model import Ridge

import emotion_regression as prior

ROOT = Path(os.getenv("ROOT", "/scratch/taosif/HBN_FMRI"))
RESULTS = Path(__file__).resolve().parents[1] / "results"
ARCHIVE = RESULTS / "comparison/emotion_benchmark_common_v01/8859760"  # deleted in cleanup; common_cohort.tsv retained at retained_validation_results/cohort/
EXPERIMENT = "demographic_validation_v01"
ORIGINAL = dict(zip(("O1","O2","O3","O4","O5"),("B1","E0","B3","B4","B5")))
HISTORICAL = dict(zip(ORIGINAL, ("D1_rest","A0","D2_pair","D3_change","D4_absolute")))
HIST_RECEIPT = dict(zip(ORIGINAL, ("R3","R2","R4","R5","R6")))
PAIRS = [(t,r) for t in prior.TARGETS for r in ORIGINAL] + [
    ("externalizing","E9"),("externalizing","E11"),("internalizing","E16s")]
SEPARATE = {("externalizing","O2"),("externalizing","O3"),("internalizing","O3"),
            ("internalizing","O5"),("internalizing","E16s")}
ALPHAS = (*prior.RIDGE_ALPHAS,3000,10000)
BLOCK_IMAGE = (1,10,100,1000,10000)
BLOCK_DEM = (.01,.1,1,10,100)
AGE_COLUMNS = {1:(0,),2:(1,),3:(0,1),4:(0,1,2),6:(0,),7:(1,),8:(0,1)}
TOL = 1e-10


def read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def demo_design(age, sex, tr, va):
    mean, sd = age[tr].mean(), age[tr].std()
    prior.require(sd>0,"Age has zero training variance")
    def matrix(ix):
        a, s = (age[ix]-mean)/sd, sex[ix]
        return np.c_[a,s,a*s]
    return matrix(tr),matrix(va),mean,sd


def ridge_path(x,z,y,alphas):
    """Intercept is unpenalized. Reuse the centered SVD across penalties."""
    center = x.mean(0)
    u,d,v = svd(x-center,full_matrices=False,check_finite=False)
    outcome = y-y.mean()
    weights = d[:,None] * (u.T@outcome)[:,None] / (d[:,None]**2+np.asarray(alphas))
    return (z-center)@v.T@weights+y.mean()


def candidate_grid(model, separate):
    if model==0:
        return [(None,None,None)]
    if separate:
        return [(8,a,b) for a,b in itertools.product(BLOCK_IMAGE,BLOCK_DEM)]
    if model<=4:
        return [(None,a,None) for a in ALPHAS]
    return [(n,a,None) for n in prior.PCA_COMPONENTS
            for a in (prior.RIDGE_ALPHAS if model in (5,13) else ALPHAS)]


class Split:
    def __init__(self,data,spec,age,sex,tr,va,maximum=64):
        self.tr,self.va=tr,va
        self.a,self.b,self.mean,self.sd=demo_design(age,sex,tr,va)
        self.x=self.z=None
        self.rank=0
        if spec:
            x,z,_=prior.feature_matrices(data,spec,tr,va)
            x,z=prior.standardize(x,z)
            self.x,self.z,self.rank=prior.project(x,z,maximum)

    def matrices(self,m,n):
        cols=AGE_COLUMNS.get(m,(0,1,2))
        result=[]
        for x,d in ((self.x,self.a),(self.z,self.b)):
            demo=d[:,cols]
            if m<=4:
                result.append((None,demo))
                continue
            x=x[:,:n]
            img=[x]
            if m in (10,12):
                img.append(x*d[:,0,None])
            if m in (11,12):
                img.append(x*d[:,1,None])
            result.append((np.column_stack(img),demo))
        return result

    def predict(self,m,choices,y,residual=None):
        tr,va=self.tr,self.va
        if m==0:
            return {choices[0]:np.full(len(va),y[tr].mean())}
        output={}
        for n,group in itertools.groupby(choices,key=lambda c:c[0]):
            group=list(group)
            if n is not None and n>self.rank:
                continue
            if m==13:
                alpha, train_base, held_base=residual
                p=ridge_path(self.x[:,:n],self.z[:,:n],y[tr]-train_base,[c[1] for c in group])+held_base[:,None]
            else:
                (x,d),(z,e)=self.matrices(m,n)
                if group[0][2] is not None:
                    # Scale columns by inverse sqrt of their penalties and fit unit Ridge.
                    p=np.column_stack([ridge_path(np.c_[x/np.sqrt(a),d/np.sqrt(b)],
                        np.c_[z/np.sqrt(a),e/np.sqrt(b)],y[tr],[1])[:,0] for _,a,b in group])
                else:
                    if x is not None:
                        d,e=np.c_[x,d],np.c_[z,e]
                    p=ridge_path(d,e,y[tr],[c[1] for c in group])
            output.update(zip(group,p.T))
        return output


def demographic_residual(age,sex,y,split,groups):
    losses=np.zeros(len(ALPHAS))
    seen=set()
    for group in groups:
        va=np.asarray([i for i in group if i in set(split.tr)])
        if not len(va):
            continue
        tr=split.tr[~np.isin(split.tr,va)]
        prior.split_check(tr.tolist(),va.tolist(),set(split.tr))
        prior.require(not seen.intersection(va),"Overlapping residual tuning groups")
        seen.update(va)
        a,b,_,_=demo_design(age,sex,tr,va)
        p=ridge_path(a,b,y[tr],ALPHAS)
        losses+=((p-y[va,None])**2).sum(0)
    prior.require(seen==set(split.tr),"Incomplete residual tuning validation")
    alpha=ALPHAS[int(np.argmin(losses))]
    model=Ridge(alpha=alpha).fit(split.a,y[split.tr])
    return alpha,model.predict(split.a),model.predict(split.b)


def fit_models(data,spec,age,sex,target,roster,models):
    y=data.y[target]
    output={key:([],[]) for key in models}
    for outer,((tr,va),inners) in enumerate(data.splits(roster),1):
        groups=[v for _,v in inners]
        splits=[Split(data,spec,age,sex,t,v) for t,v in inners]
        residuals=[demographic_residual(age,sex,y,s,groups) for s in splits] if (13,False) in models else [None]*4
        # Cache the outer transformation by its exact selected PCA width.
        outer_splits={}
        for m,separate in models:
            options=candidate_grid(m,separate)
            losses={}
            scores=[s.predict(m,options,y,res) for s,res in zip(splits,residuals)]
            for option in options:
                if all(option in values for values in scores):
                    losses[option]=sum(float(np.sum((values[option]-y[s.va])**2))
                                       for s,values in zip(splits,scores))
            prior.require(losses,f"No eligible candidate {m}, outer {outer}")
            choice=min(losses,key=losses.get)
            n,a,b=choice
            if n not in outer_splits:
                outer_splits[n]=Split(data,spec if n else None,age,sex,tr,va,n or 8)
            s=outer_splits[n]
            residual=demographic_residual(age,sex,y,s,groups) if m==13 else None
            pred=s.predict(m,[choice],y,residual)[choice]
            rows,selected=output[m,separate]
            selected.append(dict(outer_fold=outer,components=n,alpha=a,demographic_penalty=b,
                                 residual_demographic_alpha=residual[0] if residual else None,
                                 pooled_inner_mse=losses[choice]/len(tr),
                                 age_training_mean=s.mean,age_training_sd=s.sd,
                                 eligible_candidates=len(losses)))
            rows.extend(dict(participant_id=data.ids[i],outer_fold=outer,observed=y[i],predicted=p)
                        for i,p in zip(va,pred))
    return output


def synthetic_checks():
    x=np.arange(20,dtype=float).reshape(5,4)
    z=x[1:]+.2
    y=np.array([3.,1.,0.,5.,4.])
    for i,a in enumerate(ALPHAS):
        prior.require(np.allclose(ridge_path(x,z,y,ALPHAS)[:,i],Ridge(alpha=a).fit(x,y).predict(z),atol=TOL),
                      "Ridge path disagrees with sklearn")
    a,b,mean,sd=demo_design(np.array([5.,7.,99.]),np.array([0.,1.,1.]),np.array([0,1]),np.array([2]))
    prior.require(mean==6 and sd==1 and np.array_equal(a,[[-1,0,0],[1,1,1]])
                  and np.array_equal(b,[[93,1,93]]),"Training-only age coding")
    split=Split.__new__(Split)
    split.x,split.z,split.a,split.b=x,z,np.c_[y, y>2, y*(y>2)],np.c_[y[1:],y[1:]>2,y[1:]*(y[1:]>2)]
    (img,dem),_=split.matrices(12,2)
    prior.require(np.array_equal(img,np.c_[x[:,:2],x[:,:2]*y[:,None],x[:,:2]*(y[:,None]>2)])
                  and np.array_equal(dem,split.a),"Interaction formula")


def load_inputs(dest):
    data=prior.Data(ROOT)
    covered=prior.read_fields(ROOT/prior.PHENOTYPE,"\t",["age","sex"],set(data.ids))
    prior.require(set(covered)==set(data.ids),"Demographics coverage mismatch")
    age=np.asarray([float(covered[p][0]) for p in data.ids])
    sex_labels=[covered[p][1] for p in data.ids]
    prior.require(set(sex_labels)=={"Female","Male"} and np.isfinite(age).all() and (age>0).all(),
                  "Invalid demographic values")
    sex=np.asarray([float(s=="Male") for s in sex_labels])
    prior.require(sex.sum()==274 and len(sex)-sex.sum()==175
                  and np.allclose([age.mean(),age.min(),age.max()],[11.572607,5.161989,21.899041],rtol=0,atol=1e-6),
                  "Unexpected verified demographic distribution")
    dictionary=(ROOT/prior.PHENOTYPE).with_suffix(".json").read_text()
    age_definition=json.JSONDecoder().raw_decode(dictionary[re.search(r'"age"\s*:\s*',dictionary).end():])[0]
    prior.require("scan/intake" in age_definition["Description"],"Age dictionary definition changed")
    prior.table(dest/"demographic_coverage.tsv",[dict(matched=len(age),missing=0,female=175,male=274,
                mean_age=age.mean(),min_age=age.min(),max_age=age.max(),definition=age_definition["Description"])])
    frozen=read(ARCHIVE/"common_cohort.tsv")
    prior.require(frozen.participant_id.is_unique and set(frozen.participant_id)==data.common,"Common roster mismatch")
    for row in frozen.itertuples():
        prior.require(row.outer_fold==data.outer_assignment[row.participant_id] and
                      json.loads(row.inner_validation_folds)==data.inner_assignment[row.participant_id],"Common fold mismatch")
    historical=json.loads(prior.archived_section(ROOT/prior.ANATOMY,"Nested cohort memberships","json"))["449"]
    for old,now in zip(historical,data.frozen,strict=True):
        prior.require(old["train"]==now["train"] and old["val"]==now["val"] and old["inner"]==now["inner"],
                      "Archived 449 folds differ")
    return data,age,sex


class Study:
    def __init__(self,dest,job,data,age,sex):
        self.dest,self.job,self.data,self.age,self.sex=dest,job,data,age,sex
        self.registry=prior.registry()
        self.reference=read(ARCHIVE/"performance_summary.tsv")
        self.history=pd.read_csv(io.StringIO(prior.archived_section(ROOT/prior.ANATOMY,
            "Participant-level OOF predictions","tsv")),sep="\t",float_precision="round_trip")
        self.receipts=json.loads(prior.archived_section(ROOT/prior.TEMPORAL,"Archived reference receipt","json"))
        self.old_choices=json.loads(prior.archived_section(ROOT/prior.TEMPORAL,"Fold fits, choices and failures","json"))
        self.summary={}
        self.predictions={}
        self.cohorts={}
        self.pairs=[]
        self.site={p:r["site"] for p,r in data.meta.items()}
        self.checked_sources={}
        self.skipped=9  # Externalizing E11 max availability is the identical common fit for DEM5–DEM13.

    def source(self,target,rep,label,participants):
        key=ORIGINAL.get(rep,rep)
        spec=self.registry[key]
        found=self.reference[(self.reference.target==target)&(self.reference.configuration==key)&
                 (self.reference.roster_sha256==prior.roster_key(participants))]
        if len(found):
            prior.require(len(found)==1,"Ambiguous archived imaging result")
            folder=(ARCHIVE/found.iloc[0].path).resolve()
            cfg=prior.read_json(folder/"config.json")
            pred=prior.verify_result(folder,self.data,spec,target,cfg["cohort"],participants)
            self.checked_sources[str(folder/"predictions.tsv")]=prior.digest(folder/"predictions.tsv")
            selected=read(folder/"selected_hyperparameters.tsv").to_dict("records")
            return pred,selected,str(folder)
        if label=="maxavail_449" and rep in HISTORICAL:
            key=f"449/{target}/{HISTORICAL[rep]}"
            tag=f"449/{target}/{HIST_RECEIPT[rep]}"
            h=self.history[self.history.configuration.eq(key)].rename(columns={"participant":"participant_id","fold":"outer_fold"})
            receipt=self.receipts[tag]
            prior.require(len(h)==449 and receipt["max_absolute_prediction_error"]<=TOL,"Historical verification missing")
            actual=prior.metrics(h.observed,h.predicted)
            prior.require(all(abs(actual[k]-receipt["metrics"][k])<=TOL for k in ("r2","mae","rmse","pearson","spearman")),
                          "Historical metrics mismatch")
            selected=[dict(outer_fold=r["fold"],components=r["selected"][3],alpha=r["selected"][4])
                      for r in self.old_choices[tag]["folds"]]
            return h,selected,f"{prior.ANATOMY} #{key}"
        return None

    def save(self,target,rep,label,roster,model,separate,rows,selected,source=None):
        code=f"DEM{model}"+("_separate" if separate else "")
        name=f"{rep}_{code}_{label}" if rep else f"{code}_{label}"
        path=RESULTS/target/name/EXPERIMENT/self.job
        path.mkdir(parents=True,exist_ok=False)
        identifier=target,rep,label,model,separate
        with (path/"log.txt").open("x",buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                spec=self.registry[ORIGINAL.get(rep,rep)] if rep else None
                config=dict(target=target,representation=rep,cohort=label,model=code,job_id=self.job,
                            job_name=os.environ["SLURM_JOB_NAME"],source=source,formula=spec.definition if spec else None,
                            data_sha256=self.data.identities,roster_sha256=prior.roster_key(roster),
                            candidate_grid=candidate_grid(model,separate),age_scaling="training mean, population SD",
                            sex_coding=dict(Female=0,Male=1))
                prior.write_json(path/"config.json",config)
                p=pd.DataFrame(rows)[["participant_id","outer_fold","observed","predicted"]].sort_values("participant_id")
                p=p.assign(target=target,representation=rep,model=code,cohort=label)
                prior.table(path/"predictions.tsv",p)
                p=read(path/"predictions.tsv").reset_index(drop=True)
                prior.require(p.participant_id.tolist()==sorted(roster) and p.participant_id.is_unique and
                      p.outer_fold.tolist()==[self.data.outer_assignment[i] for i in p.participant_id] and
                      np.array_equal(p.observed,self.data.y[target][[self.data.design[i] for i in p.participant_id]]) and
                      np.isfinite(p.predicted).all(),"Prediction accounting or frozen outcome mismatch")
                prior.require([r["outer_fold"] for r in selected]==list(range(1,6)),"Missing fit selections")
                if model!=0:
                    allowed=set(candidate_grid(model,separate))
                    prior.require(all((r["components"],r["alpha"],r.get("demographic_penalty")) in allowed
                                      for r in selected),"Saved parameters outside fixed grid")
                prior.table(path/"selected_hyperparameters.tsv",selected)
                prior.table(path/"fold_metrics.tsv",[dict(outer_fold=i,**prior.metrics(f.observed,f.predicted))
                            for i,f in p.groupby("outer_fold")])
                metrics=prior.metrics(p.observed,p.predicted)
                prior.write_json(path/"metrics.json",metrics)
                prior.write_json(path/"completion.json",dict(status="PASS",reused=bool(source),
                                 prediction_sha256=prior.digest(path/"predictions.tsv")))
                self.predictions[identifier]=p
                self.summary[identifier]=dict(target=target,representation=rep,cohort=label,
                   model=code,reused=bool(source),source=source,path=os.path.relpath(path,self.dest),**metrics)
                print(config,prior.clean(metrics),flush=True)
            except Exception as exc:
                traceback.print_exc()
                prior.write_json(path/"completion.json",dict(status="FAIL",error=str(exc)))
                raise

    def run(self):
        for target,rep in PAIRS:
            spec=self.registry[ORIGINAL.get(rep,rep)]
            rosters=[("common_390",self.data.common)]
            maximum=self.data.intersection(spec.blocks)
            if maximum!=self.data.common:
                rosters.append((f"maxavail_{len(maximum)}",maximum))
            for label,ids in rosters:
                print(target,rep,label,flush=True)
                self.cohorts[target,rep,label]=ids
                found=self.source(target,rep,label,ids)
                if label=="maxavail_425":
                    prior.require(found is not None and set(found[0].participant_id)==ids,"Archived broad roster mismatch")
                if found:
                    p,selections,source=found
                else:
                    p,_,_,selections,_,_=prior.fit(self.data,spec,target,ids,False)
                    source=None
                self.save(target,rep,label,ids,5,False,p,selections,source)
                if (target,"",label,0,False) not in self.summary:
                    fits=fit_models(self.data,None,self.age,self.sex,target,ids,[(i,False) for i in range(5)])
                    for (i,sep),(rows,sel) in fits.items():
                        self.save(target,"",label,ids,i,sep,rows,sel)
                specs=[(i,False) for i in range(6,14)]
                if label!="common_390" and (target,rep) in SEPARATE:
                    specs.extend((i,True) for i in (8,10,12))
                for (i,sep),(rows,sel) in fit_models(self.data,spec,self.age,self.sex,target,ids,specs).items():
                    self.save(target,rep,label,ids,i,sep,rows,sel)

    def pair(self,k,r,category):
        candidate,ref=self.summary[k],self.summary[r]
        stats,_,_=prior.paired(self.predictions[k],self.predictions[r],self.site)
        self.pairs.append(dict(target=k[0],cohort=k[2],representation=k[1],model=candidate["model"],
             reference_representation=r[1],reference_model=ref["model"],category=category,
             candidate_path=candidate["path"],reference_path=ref["path"],**stats))

    def compare(self):
        for k in self.summary:
            target,rep,label,m,sep=k
            if m<=5:
                continue
            self.pair(k,(target,rep,label,5,False),"versus imaging only")
            matched={6:1,7:2,8:3}.get(m,4)
            self.pair(k,(target,"",label,matched,False),"incremental imaging")
            if matched!=4:
                self.pair(k,(target,"",label,4,False),"versus DEM4")
            if m in (10,11,12,13):
                self.pair(k,(target,rep,label,9,False),"interaction or residual versus additive")
            if sep:
                self.pair(k,(target,rep,label,m,False),"separate versus shared penalty")
        for target in prior.TARGETS:
            emotions=[r for t,r in PAIRS if t==target and r not in ORIGINAL]
            for m in range(5,14):
                for r in emotions:
                    for original in ORIGINAL:
                        self.pair((target,r,"common_390",m,False),(target,original,"common_390",m,False),
                                  "emotion versus original")
                for cohort in ("common_390","maxavail_449"):
                    for r in ("O1","O2","O4","O5"):
                        self.pair((target,"O3",cohort,m,False),(target,r,cohort,m,False),"Movie + Rest comparison")

    def report(self):
        d=self.dest
        summary=pd.DataFrame(self.summary.values())
        paired=pd.DataFrame(self.pairs)
        incremental=paired[paired.category.eq("incremental imaging")]
        vs_image=paired[paired.category.eq("versus imaging only")]
        settings=["target","representation","cohort","model"]
        add=summary[summary.model.isin(["DEM6","DEM7","DEM8","DEM9"])]
        interact=summary[summary.model.isin(["DEM10","DEM11","DEM12"])]
        groups={
            "Imaging only":summary[summary.model.eq("DEM5")],
            "Demographics only":summary[summary.model.isin(["DEM1","DEM2","DEM3","DEM4"])],
            "Additive":add,"Interaction":interact,
            "Movie + Rest":summary[summary.representation.eq("O3")],
            "Emotion-aware":summary[summary.representation.isin(["E9","E11","E16s"])],
            "Overall":summary,
        }
        top=[]
        for target in prior.TARGETS:
            for cohort in ("common_390","maxavail_449","maxavail_425"):
                for label,frame in groups.items():
                    t=frame[frame.target.eq(target)&frame.cohort.eq(cohort)]
                    if len(t):
                        best=t.sort_values(["mse","model","representation"]).iloc[0]
                        top.append(dict(group=label,**best.to_dict()))
                t=incremental[incremental.target.eq(target)&incremental.cohort.eq(cohort)]
                if len(t):
                    row=t.sort_values(["delta_mse","model","representation"]).iloc[0]
                    best=summary[summary.path.eq(row.candidate_path)].iloc[0]
                    top.append(dict(group="Strongest incremental imaging",**best.to_dict()))
        leaders=pd.DataFrame(top)
        leaders=leaders.merge(incremental[settings+["reference_model","delta_mse","delta_r2","ci_low",
              "ci_high","delta_r2_ci_low","delta_r2_ci_high","folds_improved"]],how="left",on=settings,
              validate="many_to_one")
        for name,frame in {
            "performance_summary":summary,"paired_comparisons":paired,
            "demographic_baselines":summary[summary.representation.eq("")],
            "interaction_comparisons":paired[paired.category.isin(
                  ["interaction or residual versus additive","separate versus shared penalty"])],
            "representation_comparisons":paired[paired.category.isin(["emotion versus original","Movie + Rest comparison"])],
            "recommended_configurations":leaders,
        }.items():
            prior.table(d/f"{name}.tsv",frame)
        expected=25*9+15+6*5
        prior.require(len(summary)==expected and len(self.cohorts)==25,"Experiment accounting")
        for path,sha in {**{str(self.data.root/p):h for p,h in self.data.identities.items()},**self.checked_sources}.items():
            prior.require(prior.digest(Path(path))==sha,f"Protected input changed: {path}")
        make_plots(summary,d)
        sections=["# Demographic-aware anatomical PCA–ridge validation",
            f"Completed {len(summary)} unique fits or archived reuses with {int(summary.n.sum()):,} held-out predictions. "
            "The primary comparison uses the frozen 390-participant all-emotion roster. "
            "Secondary analyses use the exact archived 449-participant original or 425-participant broad-valence roster. "
            "Externalizing E11 already uses its full available roster. Its nine shared-penalty models are counted once. "
            "Cohort sizes differ across the primary and secondary analyses, so choose models within matched cohorts.",
            "## Methods",
            "Age at scan/intake and recorded sex came from the original HBN phenotype metadata. Only the identifier, age "
            "and sex columns were selected from that TSV. Female = 0 and Male = 1. Age uses the training mean and "
            "population SD. Age-by-sex is the product of standardized age and raw binary sex. Interaction products "
            "use these demographic columns and unwhitened PCA scores, without post-product standardization. "
            "Imaging uses training median imputation, standardization and full-SVD PCA with the fixed grid. O3 reuses the "
            "archived Rest-then-Movie column order. E16s subtracts comparable whole-Rest RMS after anatomical aggregation. "
            "Age, sex and interactions enter after PCA. All models use an unpenalized intercept and pooled original-scale "
            "inner MSE, with the earliest candidate winning exact ties. Shared demographic-containing direct models "
            "use the imaging-only grid plus 3000 and 10000. DEM13 uses the original imaging penalties for residuals "
            "and the demographic grid for its DEM4 fit. DEM13 tunes its demographic penalty using the other frozen "
            "inner fold groups within each training partition, refitting DEM4 on that partition before learning imaging "
            "residuals. For separate penalties (8 PCs), the objective is squared error plus imaging alpha times the "
            "squared norm of imaging and demographic–imaging coefficients, plus demographic alpha times the squared "
            "norm of the demographic coefficients. The feature values otherwise follow the shared-penalty design.",
            "Paired 95% intervals use 5,000 deterministic participant bootstrap resamples stratified by outer test fold. "
            "Negative ΔMSE favors the candidate and positive ΔR² favors the candidate. The intervals condition on the "
            "saved fitted predictions. Model searches on these overlapping development cohorts are exploratory.",
            "## Primary leaders",
            md(leaders[leaders.cohort.eq("common_390")][["target","group","representation","model","n","r2","mse",
               "reference_model","delta_mse","ci_low","ci_high","folds_improved"]]),
            "## Maximum-availability leaders",
            md(leaders[leaders.cohort.ne("common_390")][["target","cohort","group","representation","model","n","r2",
               "mse","reference_model","delta_mse","ci_low","ci_high","folds_improved"]]),
            "## Paired interpretation"]
        for target in prior.TARGETS:
            t=incremental[incremental.target.eq(target)&incremental.cohort.eq("common_390")]
            v=vs_image[vs_image.target.eq(target)&vs_image.cohort.eq("common_390")]
            a=paired[(paired.target==target)&paired.cohort.eq("common_390")&
                     paired.category.eq("interaction or residual versus additive")&paired.model.isin(["DEM10","DEM11","DEM12"])]
            b=t.sort_values("delta_mse").iloc[0]
            sections.append(f"- **{target.capitalize()}**. {int(v.delta_mse.lt(0).sum())}/{len(v)} shared-penalty models "
                f"lowered MSE versus imaging alone, including {int(v.ci_high.lt(0).sum())} intervals wholly below zero. "
                f"{int(t.delta_mse.lt(0).sum())}/{len(t)} lowered MSE versus their matched demographic baseline, including "
                f"{int(t.ci_high.lt(0).sum())} intervals wholly below zero. The strongest incremental result was "
                f"{b.representation} {b.model} versus {b.reference_model}, ΔMSE {b.delta_mse:+.5f} "
                f"[{b.ci_low:+.5f}, {b.ci_high:+.5f}] and {b.folds_improved}/5 folds improved. "
                f"{int(a.delta_mse.lt(0).sum())}/{len(a)} interaction models lowered MSE versus DEM9, including "
                f"{int(a.ci_high.lt(0).sum())} intervals wholly below zero.")
        sep=paired[paired.category.eq("separate versus shared penalty")]
        sections.append(f"Separate penalties improved {int(sep.delta_mse.lt(0).sum())}/{len(sep)} matched fits numerically, "
                        f"with {int(sep.ci_high.lt(0).sum())} intervals below zero. The detailed tables include all model, "
                        "representation and residual comparisons. No models were promoted.")
        sections.extend(["## Verification and allocation",
            "Demographic coverage, frozen splits, archived matches and parameter grids passed. Saved predictions were "
            "read back to verify participant coverage, target values and fold assignments, and pooled metrics and paired "
            "effects were recomputed from those rows. Checked production and archived input hashes passed postflight. "
            "Reserve targets and imaging were excluded. [Scheduler accounting](scheduler_accounting.tsv)"])
        (d/"report.md").write_text("\n\n".join(sections)+"\n")
        cache=d/".matplotlib"
        if cache.exists():
            shutil.rmtree(cache)
        return dict(status="COMPLETE",verification="PASS",completed=len(summary),reused=int(summary.reused.sum()),
                    skipped=self.skipped,failed=0,prediction_rows=int(summary.n.sum()),
                    paired_comparisons=len(paired),job_id=self.job,report_sha256=prior.digest(d/"report.md"),
                    scheduler_postflight="PENDING")


def md(df):
    def cell(v):
        return "—" if pd.isna(v) or v=="" else f"{v:.5f}" if isinstance(v,float) else str(v)
    return "\n".join(["| "+" | ".join(df.columns)+" |","| "+" | ".join(["---"]*len(df.columns))+" |"]+
             ["| "+" | ".join(cell(v) for v in row)+" |" for row in df.itertuples(index=False,name=None)])


def make_plots(summary,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=dest/"plots"
    folder.mkdir()
    for target in prior.TARGETS:
        base=summary[summary.target.eq(target)&summary.cohort.eq("common_390")]
        fig,axs=plt.subplots(2,1,figsize=(9,7),layout="constrained")
        demo=base[base.representation.eq("")]
        axs[0].bar(demo.model,demo.r2,color="#287271")
        axs[0].set(title=f"{target.capitalize()} demographics (n=390)",ylabel="OOF R²")
        base=base[base.model.isin(["DEM5","DEM8","DEM9","DEM10","DEM11","DEM12"])&base.representation.ne("")]
        base.pivot(index="representation",columns="model",values="r2").plot.bar(ax=axs[1],rot=0)
        axs[1].set(title="Original and emotion-aware imaging",ylabel="OOF R²",xlabel="")
        for ax in axs:
            ax.axhline(0,color=".4",lw=.7)
        fig.savefig(folder/f"{target}.pdf")
        plt.close(fig)


def receipt(job):
    d=RESULTS/"comparison"/EXPERIMENT/job
    fields="JobIDRaw,JobName,State,ElapsedRaw,AllocCPUS,CPUTimeRAW,AllocTRES,ExitCode"
    result=subprocess.check_output(["sacct","-X","-n","-P","-j",job,"-o",fields],text=True)
    rows=list(csv.DictReader(io.StringIO(fields.replace(",","|")+"\n"+result),delimiter="|"))
    prior.require(len(rows)==1 and rows[0]["State"]=="COMPLETED" and "gpu" not in rows[0]["AllocTRES"],
                  "Scheduler postflight")
    hours=int(rows[0]["CPUTimeRAW"])/3600
    prior.require(hours<5,"CPU allocation ceiling")
    prior.table(d/"scheduler_accounting.tsv",rows)
    p=d/"report.md"
    old=p.read_text()
    if "\n\nSlurm job " in old:
        old=old.split("\n\nSlurm job ")[0]
    p.write_text(old.rstrip()+f"\n\nSlurm job {job} used **{hours:.5f} allocated CPU core-hours** with zero GPUs.\n")
    status=prior.read_json(d/"completion.json")
    status.update(cpu_core_hours=hours,scheduler_postflight="PASS",report_sha256=prior.digest(p))
    prior.write_json(d/"completion.json",status)
    print(status)


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--receipt":
        prior.require(sys.argv[2].isdecimal(),"Numeric receipt job ID required")
        receipt(sys.argv[2])
        return
    job=os.environ["SLURM_JOB_ID"]
    prior.require(job.isdecimal() and os.environ["EXPERIMENT_NAME"]==EXPERIMENT and len(sys.argv)==1,
                  "Run via the Slurm wrapper")
    d=RESULTS/"comparison"/EXPERIMENT/job
    try:
        synthetic_checks()
        data,age,sex=load_inputs(d)
        study=Study(d,job,data,age,sex)
        study.run()
        study.compare()
        status=study.report()
        prior.write_json(d/"completion.json",status)
        print(status,flush=True)
    except Exception as err:
        prior.write_json(d/"completion.json",dict(status="FAIL",error=str(err)))
        raise


if __name__=="__main__":
    main()

# ROOT=/scratch/taosif/HBN_FMRI
# EXP=demographic_validation_v01
# JOB=$(sbatch --parsable --export=ALL,ROOT="$ROOT",EXPERIMENT_NAME="$EXP" "$ROOT/models/emotion_aware_regression/validation/slurms/demographic_regression.slurm")
# After Slurm records COMPLETED:
# OPENBLAS_NUM_THREADS=1 "$ROOT/fmri_env/bin/python" -B "$ROOT/models/emotion_aware_regression/validation/scripts/demographic_regression.py" --receipt "$JOB"
