"""Shared, deterministic dataset validation and evaluation."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import softmax

FEATURES = ["duration_s","speed_mean_px","speed_max_px","speed_std_px","track_quality",
            "brightness","sharpness","audio_rms","audio_peak","audio_filtered_centroid_hz",
            "audio_filtered_flux","audio_filtered_onsets_per_s","audio_filtered_interval_s","audio_snr_db"] + [f"filtered_mfcc_{i}" for i in range(13)]
LEGACY_VERSION = "motion-audio-v2"
VERSION = "motion-audio-v3"
CYCLE_VERSION = "motion-audio-cycle-v1"
SUPPORTED_VERSIONS = {LEGACY_VERSION, VERSION, CYCLE_VERSION}

def load(path, allow_synthetic=False, feature_version=None, allow_auto_labels=False):
    if feature_version is not None and feature_version not in SUPPORTED_VERSIONS:
        raise ValueError("Unsupported feature version")
    rows, seen = [], set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        # A late manual label has no verified reveal time and may cross a device reboot.
        env = r.get("environment") or {}
        audit = r.get("truth_audit") or []
        # An automatically read label can be independently reviewed in the app.
        verified_auto = (env.get("label_source")=="manual_verified" and
                         env.get("original_label_source")=="auto_pips" and
                         bool(env.get("verified_at_epoch_ms")) and
                         (not audit or audit[-1].get("new_truth")==r.get("truth")))
        if audit and not verified_auto:
            continue
        if env.get("cycle_invalid") or env.get("label_source") == "manual_late":
            continue
        # Visible-pip detection is heuristic and needs independent verification.
        if env.get("label_source") == "auto_pips" and not allow_auto_labels:
            continue
        if r.get("demo", False) and not allow_synthetic:
            continue
        if r.get("feature_version") not in SUPPORTED_VERSIONS:
            continue
        if feature_version is not None and r.get("feature_version") != feature_version:
            continue
        if not r.get("truth") or len(r["truth"]) != 3 or any(type(x) is not int or not 1 <= x <= 6 for x in r["truth"]):
            continue
        if not (r["started_ns"] <= r["stopped_ns"] <= r["locked_ns"] < r["revealed_ns"]):
            raise ValueError(f"Invalid timestamps at line {line_no}")
        if r["id"] in seen:
            raise ValueError(f"Duplicate id at line {line_no}")
        seen.add(r["id"])
        x = np.asarray(r["features"], dtype=float)
        if x.shape != (len(FEATURES),) or not np.isfinite(x).all():
            raise ValueError(f"Invalid features at line {line_no}")
        rows.append(r)
    if not rows:
        raise ValueError("No complete rows")
    if len({r["feature_version"] for r in rows}) != 1:
        raise ValueError("Mixed feature versions: select one version before training")
    return rows

def modality_rows(rows, modality):
    """Quality policy shared with the app. Legacy rows are fusion-only."""
    out=[]
    for r in rows:
        env=r.get("environment") or {}
        if env:
            visual=bool(env.get("visual_good",False))
            audio=bool(env.get("audio_good",False))
            sync=bool(env.get("sync_ok",False))
            ok={"image_only":visual,"audio_only":audio,"fusion":visual and audio and sync}[modality]
        else:
            ok=bool(r.get("quality_ok",False)) if modality=="fusion" else False
        out.append({**r,"quality_ok":ok})
    return out

def modality_mask(name):
    d=len(FEATURES)
    return {"image_only":np.arange(d)<7,"audio_only":np.arange(d)>=7,
            "fusion":np.ones(d,dtype=bool)}[name]

def noise_group_report(rows, probabilities, threshold, in_domain=None):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r.get("environment") or {}).get("noise_category","unlabelled")].append(i)
    # Preserve the online decisions made across all environments in each session.
    selected=selection_mask(rows,probabilities,threshold,in_domain)
    return {name:evaluate([rows[i] for i in ix],probabilities[ix],threshold,
                          None if in_domain is None else in_domain[ix],selected[ix])
            for name,ix in groups.items()}

def selection_mask(rows, probabilities, threshold, in_domain=None):
    hit=1-probabilities[:,:,0]
    confidence=hit.max(axis=1)
    selected=np.zeros(len(rows),dtype=bool)
    if in_domain is None: in_domain=np.ones(len(rows),dtype=bool)
    sessions=defaultdict(list)
    for i,r in enumerate(rows): sessions[r["session_id"]].append(i)
    for ids in sessions.values():
        ids.sort(key=lambda i: rows[i]["round"])
        used=set()
        for i in ids:
            block=(rows[i]["round"]-1)//10
            if block not in used and in_domain[i] and rows[i].get("quality_ok",True) and confidence[i]>=threshold:
                selected[i]=True; used.add(block)
    return selected

def qualifies(metrics):
    interval=metrics.get("session_bootstrap_95")
    return metrics.get("selected",0)>=30 and interval is not None and interval[0]>91/216

def route_mode(visual,audio,sync,available):
    if visual and audio and sync and "fusion" in available: return "fusion"
    if visual and "image_only" in available: return "image_only"
    if audio and "audio_only" in available: return "audio_only"
    return None

def routed_evaluation(rows, heads_by_mode, qualified, threshold):
    """Replay the app's routing and online selection on held-out sessions."""
    x,_=arrays(rows)
    predictions={}
    domains={}
    for mode,heads in heads_by_mode.items():
        xm=x.copy(); xm[:,~modality_mask(mode)]=0
        predictions[mode]=predict(heads,xm)
        domains[mode]=domain_mask(heads,xm)
    # Baseline placeholders are excluded from selection when no model is available.
    base=np.array([125,75,15,1],dtype=float)/216
    probs=np.tile(base,(len(rows),6,1))
    eligible=np.zeros(len(rows),dtype=bool)
    routed=[]
    counts=defaultdict(int)
    for i,r in enumerate(rows):
        e=r.get("environment") or {}
        mode=route_mode(bool(e.get("visual_good")),bool(e.get("audio_good")),
                        bool(e.get("sync_ok")),qualified)
        counts[mode or "none"]+=1
        if mode is not None:
            probs[i]=predictions[mode][i]
            eligible[i]=domains[mode][i]
        routed.append({**r,"quality_ok":mode is not None})
    keys=("rounds","sessions","selected","correct","coverage","selective_accuracy",
          "wilson_iid","session_bootstrap_95","matched_random_baseline")
    summary=lambda m:{k:m[k] for k in keys}
    overall=summary(evaluate(routed,probs,threshold,eligible))
    by_noise={k:summary(v) for k,v in noise_group_report(routed,probs,threshold,eligible).items()}
    return {"routes":dict(counts),"overall":overall,"by_noise":by_noise}

def arrays(rows):
    x = np.array([r["features"] for r in rows], dtype=float)
    y = np.array([[r["truth"].count(k) for k in range(1,7)] for r in rows], dtype=int)
    return x,y

def split(rows, seed=42):
    groups = sorted({r["session_id"] for r in rows})
    if len(groups) < 8:
        raise ValueError("At least 8 independent sessions are required for four group splits")
    np.random.default_rng(seed).shuffle(groups)
    n=len(groups)
    a=max(1,int(n*.55)); b=max(a+1,int(n*.70)); c=max(b+1,int(n*.82))
    sets=[set(groups[:a]),set(groups[a:b]),set(groups[b:c]),set(groups[c:])]
    return [[r for r in rows if r["session_id"] in s] for s in sets]

def split_for_deployment(rows, seed=42):
    """Keep screening separate from the final, untouched test sessions."""
    groups=sorted({r["session_id"] for r in rows})
    if len(groups)<12:
        raise ValueError("At least 12 independent sessions are required for deployment splits")
    np.random.default_rng(seed).shuffle(groups)
    n=len(groups)
    nt=max(2,round(.15*n)); ns=max(2,round(.15*n))
    nc=max(1,round(.15*n)); nv=max(1,round(.15*n))
    sizes=[n-nt-ns-nc-nv,nv,nc,ns,nt]
    result=[]; start=0
    for size in sizes:
        selected=set(groups[start:start+size]); start+=size
        result.append([r for r in rows if r["session_id"] in selected])
    return result

def predict(heads, x):
    out=[]
    for h in heads:
        z=(x-np.asarray(h["mean"]))/np.asarray(h["scale"])
        logits=(z@np.asarray(h["weights"]).T+np.asarray(h["bias"]))/h["temperature"]
        out.append(softmax(logits,axis=1))
    return np.stack(out,axis=1)  # rows, face, count

def wilson(k,n):
    if not n: return None
    z=1.95996398454; p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,c-r),min(1.,c+r)]

def domain_mask(heads,x):
    h=heads[0]
    return (np.abs((x-np.asarray(h["mean"]))/np.asarray(h["scale"]))<=8).all(axis=1)

def matched_random_baseline(rows, probabilities, selected):
    """Random round and face in the same selected session blocks, at equal coverage."""
    y=np.array([[r["truth"].count(k)>0 for k in range(1,7)] for r in rows],dtype=float)
    top=(1-probabilities[:,:,0]).argmax(axis=1)
    blocks=defaultdict(list)
    for i,r in enumerate(rows):
        blocks[(r["session_id"],(r["round"]-1)//10)].append(i)
    active={(rows[i]["session_id"],(rows[i]["round"]-1)//10) for i in np.flatnonzero(selected)}
    if not active: return None
    rates=[]; same_model=[]
    for key in sorted(active):
        ix=blocks[key]
        rates.append(float(y[ix].mean()))
        same_model.append(float(y[ix,top[ix]].mean()))
    rng=np.random.default_rng(811)
    draws=rng.binomial(1,np.array(rates),size=(500,len(rates))).mean(axis=1)
    model_draws=rng.binomial(1,np.array(same_model),size=(500,len(rates))).mean(axis=1)
    return {"selected_blocks":len(active),"random_round_and_face_mean":float(draws.mean()),
            "random_round_and_face_95":np.quantile(draws,[.025,.975]).tolist(),
            "random_round_model_face_mean":float(model_draws.mean()),
            "random_round_model_face_95":np.quantile(model_draws,[.025,.975]).tolist()}

def evaluate(rows, probabilities, threshold, in_domain=None, selected_override=None):
    y=np.array([[r["truth"].count(k) for k in range(1,7)] for r in rows],dtype=int)
    hit=1-probabilities[:,:,0]
    number=hit.argmax(axis=1)
    confidence=hit[np.arange(len(rows)),number]
    actual=y[np.arange(len(rows)),number] > 0
    if in_domain is None: in_domain=np.ones(len(rows),dtype=bool)
    selected=selection_mask(rows,probabilities,threshold,in_domain) if selected_override is None else selected_override
    sessions=defaultdict(list)
    for i,r in enumerate(rows): sessions[r["session_id"]].append(i)
    n=int(selected.sum()); k=int(actual[selected].sum())
    truth_hit=(y>0).astype(float)
    clipped=np.clip(probabilities,1e-12,1)
    loss=-np.log(np.take_along_axis(clipped,y[:,:,None],axis=2)[:,:,0]).mean()
    brier=float(np.mean((hit-truth_hit)**2))
    # Resample sessions to retain within-session dependence.
    rng=np.random.default_rng(903)
    stats=[]
    keys=list(sessions)
    if len(keys)>=2:
        for _ in range(500):
            ix=np.concatenate([sessions[keys[j]] for j in rng.integers(len(keys),size=len(keys))])
            mask=selected[ix]
            if mask.any(): stats.append(float(actual[ix][mask].mean()))
    calibration=[]
    for lo in np.arange(0,1,.1):
        mask=(hit>=lo)&(hit<lo+.1 if lo<.89 else hit<=1)
        if mask.any():
            calibration.append({"bin_start":float(lo),"n":int(mask.sum()),
                "mean_estimate":float(hit[mask].mean()),"observed":float(truth_hit[mask].mean())})
    risk_curve=[]
    for t in np.linspace(0,1,21):
        mask=confidence>=t
        risk_curve.append({"threshold":float(t),"coverage":float(mask.mean()),
            "accuracy":float(actual[mask].mean()) if mask.any() else None})
    selected_calibration=[]
    for lo in np.arange(0,1,.1):
        mask=selected & (confidence>=lo) & (confidence<lo+.1 if lo<.89 else confidence<=1)
        if mask.any():
            selected_calibration.append({"bin_start":float(lo),"n":int(mask.sum()),
                "mean_estimate":float(confidence[mask].mean()),"observed":float(actual[mask].mean())})
    return {"matched_random_baseline":matched_random_baseline(rows,probabilities,selected),
            "selected_calibration_bins":selected_calibration,"out_of_domain":int((~in_domain).sum()),
            "calibration_bins":calibration,"risk_coverage_all_rounds":risk_curve,
            "rounds":len(rows),"sessions":len(keys),"selected":n,"correct":k,
            "coverage":n/len(rows),"selective_accuracy":k/n if n else None,
            "wilson_iid":wilson(k,n),"session_bootstrap_95":np.quantile(stats,[.025,.975]).tolist() if stats else None,
            "all_round_top1_hit":float(actual.mean()),"brier_binary":brier,
            "count_log_loss":float(loss),"theoretical_hit_baseline":91/216}
