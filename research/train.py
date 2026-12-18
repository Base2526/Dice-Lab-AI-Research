"""Fit six regularized multinomial count models. Use only pre-reveal features."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from pipeline import FEATURES, VERSION, SUPPORTED_VERSIONS, load, arrays, split_for_deployment, predict, evaluate, domain_mask, modality_rows, modality_mask, noise_group_report, qualifies, routed_evaluation

def fit_head(x,y,xc,yc,l2=1.0):
    mean=x.mean(axis=0); scale=x.std(axis=0); scale[scale<1e-8]=1
    z=(x-mean)/scale; zc=(xc-mean)/scale
    z=np.column_stack([z,np.ones(len(z))])
    zc=np.column_stack([zc,np.ones(len(zc))])
    d=z.shape[1]
    # Weak regularization of intercepts keeps absent rare classes finite.
    penalty=np.ones((4,d))*l2; penalty[:,-1]=.1
    def objective(flat):
        w=flat.reshape(4,d); logits=z@w.T
        loss=(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]).sum()+.5*np.sum(penalty*w*w)
        grad=softmax(logits,axis=1); grad[np.arange(len(y)),y]-=1
        return float(loss),(grad.T@z+penalty*w).ravel()
    opt=minimize(objective,np.zeros(4*d),jac=True,method="L-BFGS-B",options={"maxiter":500})
    if not opt.success: print("Optimizer:",opt.message)
    w=opt.x.reshape(4,d)
    logits=zc@w.T
    def nll(t):
        q=logits/np.exp(t)
        return float(np.mean(logsumexp(q,axis=1)-q[np.arange(len(yc)),yc]))
    t=minimize_scalar(nll,bounds=(-2,2),method="bounded")
    return {"mean":mean.tolist(),"scale":scale.tolist(),"weights":w[:,:-1].tolist(),
            "bias":w[:,-1].tolist(),"classes":[0,1,2,3],"temperature":float(np.exp(t.x))}

def fit_variant(train,cal,mask):
    x,y=arrays(train); xc,yc=arrays(cal)
    # Ablations set unused features to a constant before fitting and inference.
    x[:,~mask]=0; xc[:,~mask]=0
    return [fit_head(x,y[:,k],xc,yc[:,k]) for k in range(6)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset"); p.add_argument("--out",default="model.json")
    p.add_argument("--report",default="evaluation.json"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threshold",type=float,default=.65)
    p.add_argument("--allow-synthetic",action="store_true")
    p.add_argument("--feature-version",choices=sorted(SUPPORTED_VERSIONS))
    p.add_argument("--allow-auto-labels",action="store_true",help="Research only; disables deployment approval")
    args=p.parse_args()
    if not 0<args.threshold<=1: p.error("threshold must be in (0,1]")
    rows=load(args.dataset,args.allow_synthetic,args.feature_version,args.allow_auto_labels)
    synthetic=any(r.get("demo",False) for r in rows)
    unverified_auto=any((r.get("environment") or {}).get("label_source")=="auto_pips" for r in rows)
    if synthetic and not args.allow_synthetic: raise ValueError("Synthetic data forbidden")
    train,val,cal,screen,test=split_for_deployment(rows,args.seed)
    models={}
    for name in ("image_only","audio_only","fusion"):
        mask=modality_mask(name)
        tr=[r for r in modality_rows(train,name) if r["quality_ok"]]
        ca=[r for r in modality_rows(cal,name) if r["quality_ok"]]
        if not tr or not ca:
            print("Skipping",name,"because quality-approved training/calibration rows are missing")
            continue
        heads=fit_variant(tr,ca,mask)
        vr=modality_rows(val,name); x,_=arrays(vr); x[:,~mask]=0
        models[name]=(heads,evaluate(vr,predict(heads,x),args.threshold,domain_mask(heads,x)))
    if "fusion" not in models and not models:
        raise ValueError("No quality-approved training/calibration rows")
    digest=hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    report={"synthetic":synthetic,"unverified_auto_labels":unverified_auto,"dataset_sha256":digest,"seed":args.seed,"threshold":args.threshold,
            "split_sessions":{k:len({r["session_id"] for r in v}) for k,v in zip(["train","validation","calibration","screening","test"],[train,val,cal,screen,test])},
            "validation":{k:v[1] for k,v in models.items()},"screening":{},"test":{},"test_by_noise":{}}
    for name,(heads,_) in models.items():
        mask=modality_mask(name)
        sr=modality_rows(screen,name); sx,_=arrays(sr); sx[:,~mask]=0
        report["screening"][name]=evaluate(sr,predict(heads,sx),args.threshold,domain_mask(heads,sx))
        tr=modality_rows(test,name)
        x,_=arrays(tr); x[:,~mask]=0
        probs=predict(heads,x); domain=domain_mask(heads,x)
        report["test"][name]=evaluate(tr,probs,args.threshold,domain)
        report["test_by_noise"][name]=noise_group_report(tr,probs,args.threshold,domain)
    qualified={name for name,metrics in report["screening"].items() if qualifies(metrics)}
    report["screened_modalities"]=sorted(qualified)
    report["routed_test"]=routed_evaluation(test,
        {name:v[0] for name,v in models.items()},qualified,args.threshold)
    # One predefined acceptance check applies to the entire frozen routing policy.
    report["deployment_approved"]=bool(not synthetic and not unverified_auto and qualified and qualifies(report["routed_test"]["overall"]))
    report["routing_note"]="Modalities are selected on screening sessions. The final test is a one-time acceptance check for the frozen policy. Reusing it for tuning invalidates the result."
    config_hash=hashlib.sha256(f"{digest}:{rows[0]['feature_version']}:{args.seed}:{args.threshold}:v2".encode()).hexdigest()
    report["policy_id"]=config_hash[:16]
    out=Path(args.out)
    for name,(heads,_) in models.items():
        artifact={"version":"count-logistic-"+config_hash[:10]+"-"+name,"modality":name,
                  "feature_version":rows[0]["feature_version"],"features":FEATURES,"threshold":args.threshold,
                  "synthetic":synthetic,"heads":heads,"policy_id":report["policy_id"],
                  "required_modalities":sorted(qualified),
                  "supported_sensors":{"fusion":["camera","microphone"],"image_only":["camera"],"audio_only":["microphone"]}[name],
                  "dataset_sha256":digest,"calibration_version":"temperature-v1",
                  "limitations":"Experimental. Held-out session metrics apply only to recorded conditions.",
                  "evaluation":report}
        target=out if name=="fusion" else out.with_name(out.stem+"-"+name+out.suffix)
        target.write_text(json.dumps(artifact,ensure_ascii=False,allow_nan=False))
    Path(args.report).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
