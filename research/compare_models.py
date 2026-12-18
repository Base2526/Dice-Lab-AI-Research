"""Compare count classifiers on validation sessions only, with separate calibration.

This experiment does not produce an approved Android model. The screening and
final-test sessions are reserved for the frozen deployment pipeline in train.py.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pipeline import (FEATURES, arrays, evaluate, load, modality_mask, modality_rows,
                      split_for_deployment)

PHONE_MODES={"phone_only":None,"image_phone":"image_only","audio_phone":"audio_only","fusion_phone":"fusion"}


def prepare(rows, mode):
    base=PHONE_MODES.get(mode,mode)
    prepared=modality_rows(rows,base) if base else [dict(r) for r in rows]
    x,_=arrays(prepared)
    mask=modality_mask(base) if base else np.zeros(len(FEATURES),dtype=bool)
    x[:,~mask]=0
    if mode in PHONE_MODES:
        phone=[]
        for r in prepared:
            env=r.get("environment") or {}
            a=env.get("phone_accel_samples",0)>=5
            g=env.get("phone_gyro_samples",0)>=5
            accel=max(0,float(env.get("phone_accel_rms_m_s2") or 0)) if a else 0
            gyro=max(0,float(env.get("phone_gyro_rms_rad_s") or 0)) if g else 0
            phone.append([np.log1p(accel),np.log1p(gyro),float(a),float(g)])
            r["quality_ok"]=bool((a or g) and (r.get("quality_ok",False) if base else True))
        x=np.column_stack([x,np.asarray(phone)])
    return prepared,x


def factories(seed):
    return {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=800)),
        "random_forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                       random_state=seed, n_jobs=1),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, random_state=seed),
        "svm": lambda: make_pipeline(StandardScaler(), SVC()),
    }


def compare(train, calibration, validation, mode, family, seed):
    tr,x=prepare(train,mode); ca,xc=prepare(calibration,mode); eligible,xv=prepare(validation,mode)
    ti=np.array([r["quality_ok"] for r in tr]); ci=np.array([r["quality_ok"] for r in ca])
    tr=[r for r in tr if r["quality_ok"]]; ca=[r for r in ca if r["quality_ok"]]
    if not tr or not ca:
        raise ValueError("No quality-approved training or calibration rows")
    _,y=arrays(tr); _,yc=arrays(ca); x=x[ti]; xc=xc[ci]
    probabilities=np.zeros((len(validation),6,4))
    for face in range(6):
        if len(np.unique(y[:,face]))<2:
            raise ValueError(f"Insufficient training classes for face {face+1}")
        estimator=factories(seed)[family]()
        estimator.fit(x,y[:,face])
        def scores(data):
            if family=="svm":
                z=estimator.decision_function(data)
                if z.ndim==1: z=np.column_stack([-z,z])
            else:
                z=np.log(np.clip(estimator.predict_proba(data),1e-12,1))
            full=np.full((len(data),4),-30.0)
            full[:,estimator.classes_.astype(int)]=z
            return full
        zc=scores(xc)
        def loss(log_temperature):
            z=zc/np.exp(log_temperature)
            return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(z)),yc[:,face]]))
        temperature=np.exp(minimize_scalar(loss,bounds=(-2,3),method="bounded").x)
        probabilities[:,face,:]=softmax(scores(xv)/temperature,axis=1)
    return evaluate(eligible,probabilities,.65)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--allow-synthetic",action="store_true")
    p.add_argument("--allow-auto-labels",action="store_true",help="Exploratory comparison only")
    from pipeline import SUPPORTED_VERSIONS
    p.add_argument("--feature-version",choices=sorted(SUPPORTED_VERSIONS))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",default="model-comparison.json")
    p.add_argument("--modality",choices=["fusion","image_only","audio_only","all"],default="all")
    p.add_argument("--include-phone",action="store_true",help="Also compare phone-motion features offline")
    args=p.parse_args()
    rows=load(args.dataset,args.allow_synthetic,args.feature_version,args.allow_auto_labels)
    train,val,cal,_,_=split_for_deployment(rows,args.seed)
    modes=["fusion","image_only","audio_only"] if args.modality=="all" else [args.modality]
    if args.include_phone:
        modes+=list(PHONE_MODES) if args.modality=="all" else [
            name for name,base in PHONE_MODES.items() if base in (None,args.modality)]
    result={"split":"validation only; calibration uses separate sessions",
            "feature_version":rows[0]["feature_version"],"synthetic":any(r.get("demo") for r in rows),
            "theoretical_hit_baseline":91/216,"results":{}}
    for mode in modes:
        result["results"][mode]={}
        for family in factories(args.seed):
            try:
                m=compare(train,cal,val,mode,family,args.seed)
                result["results"][mode][family]={k:m[k] for k in (
                    "rounds","selected","coverage","selective_accuracy","all_round_top1_hit",
                    "brier_binary","count_log_loss","session_bootstrap_95","calibration_bins")}
            except ValueError as e:
                result["results"][mode][family]={"unavailable":str(e)}
    Path(args.out).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(f"Validation comparison written to {args.out}")


if __name__=="__main__":
    main()
