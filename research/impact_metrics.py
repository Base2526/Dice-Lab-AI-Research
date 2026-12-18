"""Score detected impact times against independently annotated times in seconds."""
import argparse
import json
from pathlib import Path


def match_events(detected, annotated, tolerance=0.05):
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    d, a = sorted(detected), sorted(annotated)
    i = j = matched = 0
    while i < len(d) and j < len(a):
        if d[i] < a[j] - tolerance:
            i += 1
        elif a[j] < d[i] - tolerance:
            j += 1
        else:
            matched += 1
            i += 1
            j += 1
    return {"true_positives": matched, "false_positives": len(d)-matched,
            "false_negatives": len(a)-matched}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",help="App-exported JSONL")
    p.add_argument("annotations",help='JSONL with id and annotated_times_s for each round')
    p.add_argument("--tolerance",type=float,default=.05)
    args=p.parse_args()
    def read(path):
        return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    annotations={r["id"]:r["annotated_times_s"] for r in read(args.annotations)}
    totals={mode:dict(true_positives=0,false_positives=0,false_negatives=0) for mode in ("raw","filtered")}
    scored=0
    for row in read(args.dataset):
        if row["id"] not in annotations:
            continue
        env=row.get("environment") or {}
        if not all(f"{mode}_impact_times_s" in env for mode in totals):
            continue
        scored+=1
        for mode,t in totals.items():
            m=match_events(env[f"{mode}_impact_times_s"],annotations[row["id"]],args.tolerance)
            for k in t: t[k]+=m[k]
    for t in totals.values():
        tp,fp,fn=(t[k] for k in ("true_positives","false_positives","false_negatives"))
        t["precision"]=tp/(tp+fp) if tp+fp else None
        t["recall"]=tp/(tp+fn) if tp+fn else None
    print(json.dumps({"scored_rounds":scored,"tolerance_s":args.tolerance,"results":totals},indent=2))


if __name__=="__main__":
    main()
