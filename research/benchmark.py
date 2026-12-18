"""Compare model families on validation sessions only. Outputs are uncalibrated."""
import argparse,json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pipeline import load,split,arrays,evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("--allow-synthetic",action="store_true")
    p.add_argument("--xgboost",action="store_true");p.add_argument("--threshold",type=float,default=.65)
    a=p.parse_args()
    train,val,_,_=split(load(a.dataset,a.allow_synthetic))
    train=[r for r in train if r["quality_ok"]]
    x,y=arrays(train); xv,_=arrays(val)
    models={"logistic":lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
            "random_forest":lambda:RandomForestClassifier(n_estimators=200,min_samples_leaf=10,random_state=42,n_jobs=1)}
    if a.xgboost:
        from xgboost import XGBClassifier
        models["xgboost"]=lambda:XGBClassifier(n_estimators=150,max_depth=3,eval_metric="mlogloss",n_jobs=1)
    report={}
    for name,make in models.items():
        probs=np.zeros((len(val),6,4))
        for k in range(6):
            classes=np.unique(y[:,k])
            if len(classes)==1: probs[:,k,classes[0]]=1;continue
            # XGBoost requires contiguous labels.
            labels=np.searchsorted(classes,y[:,k])
            model=make();model.fit(x,labels)
            pred=model.predict_proba(xv)
            for j,c in enumerate(classes): probs[:,k,c]=pred[:,j]
        report[name]=evaluate(val,probs,a.threshold)
    print(json.dumps({"split":"validation only","calibration":"none","results":report},indent=2))
if __name__=="__main__": main()
