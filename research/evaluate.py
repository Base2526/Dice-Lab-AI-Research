import argparse,json
from pathlib import Path
from pipeline import load,arrays,predict,evaluate,domain_mask,SUPPORTED_VERSIONS,FEATURES,modality_rows,modality_mask,noise_group_report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset"); p.add_argument("model")
    p.add_argument("--allow-synthetic",action="store_true")
    p.add_argument("--allow-auto-labels",action="store_true",help="Exploratory evaluation only")
    a=p.parse_args()
    m=json.loads(Path(a.model).read_text())
    if m["feature_version"] not in SUPPORTED_VERSIONS or m["features"]!=FEATURES: raise ValueError("Feature mismatch")
    if m.get("synthetic") and not a.allow_synthetic: raise ValueError("Synthetic model")
    rows=load(a.dataset,a.allow_synthetic,m["feature_version"],a.allow_auto_labels)
    modality=m.get("modality","fusion")
    rows=modality_rows(rows,modality)
    x,_=arrays(rows); x[:,~modality_mask(modality)]=0
    probs=predict(m["heads"],x); domain=domain_mask(m["heads"],x)
    result={"overall":evaluate(rows,probs,m["threshold"],domain),
            "by_noise":noise_group_report(rows,probs,m["threshold"],domain)}
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
