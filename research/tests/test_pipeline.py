import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from pipeline import wilson,split,FEATURES,predict,evaluate

def test_distribution():
    assert sum([125,75,15,1])==216
    assert abs((1-(5/6)**3)-91/216)<1e-12

def test_wilson():
    assert wilson(0,0) is None
    lo,hi=wilson(60,300)
    assert .158 < lo < .160 and .248 < hi < .250

def test_group_split():
    rows=[{"session_id":str(s),"round":i} for s in range(20) for i in range(10)]
    parts=split(rows)
    sets=[{r["session_id"] for r in p} for p in parts]
    assert all(not (a&b) for i,a in enumerate(sets) for b in sets[i+1:])

def test_online_selection():
    rows=[{"session_id":"s","round":i+1,"truth":[4,1,2]} for i in range(10)]
    probs=np.zeros((10,6,4));probs[:,:,0]=.6;probs[:,:,1]=.4
    probs[:,3,0]=.1;probs[:,3,1]=.9
    result=evaluate(rows,probs,.8)
    assert result["selected"]==1 and result["correct"]==1

def test_feature_schema():
    assert len(FEATURES)==27 and len(set(FEATURES))==27

def test_clock_alignment():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"hardware"))
    from adapter import fit_clock
    c=fit_clock([0,1000000,2000000],[50,1000050,2000050])
    assert abs(c.slope-1)<1e-9 and c.to_host(3000000)==3000050

def test_noise_groups_preserve_global_selection():
    from pipeline import noise_group_report
    rows=[{"session_id":"s","round":i+1,"truth":[4,1,2],
           "environment":{"noise_category":"quiet" if i%2 else "loud"}} for i in range(10)]
    probs=np.zeros((10,6,4)); probs[:,:,0]=.6; probs[:,:,1]=.4
    probs[:,3,0]=.1; probs[:,3,1]=.9
    groups=noise_group_report(rows,probs,.8)
    assert sum(g["selected"] for g in groups.values())==1
    assert groups["loud"]["selected"]==1

def test_modality_gates():
    from pipeline import modality_rows,modality_mask
    rows=[{"quality_ok":True,"environment":{"visual_good":True,"audio_good":False,"sync_ok":False}},
          {"quality_ok":True}]
    assert [r["quality_ok"] for r in modality_rows(rows,"image_only")]==[True,False]
    assert [r["quality_ok"] for r in modality_rows(rows,"audio_only")]==[False,False]
    assert [r["quality_ok"] for r in modality_rows(rows,"fusion")]==[False,True]
    assert modality_mask("image_only").sum()==7
    assert modality_mask("audio_only").sum()==20

def test_impact_matching():
    from impact_metrics import match_events
    assert match_events([.1,.21,.5],[.12,.2,.9],.04)=={
        "true_positives":2,"false_positives":1,"false_negatives":1}
    assert match_events([],[],.04)["true_positives"]==0

def test_route_precedence_and_screening():
    from pipeline import route_mode,qualifies
    modes={"fusion","image_only","audio_only"}
    assert route_mode(True,True,True,modes)=="fusion"
    assert route_mode(True,True,False,modes)=="image_only"
    assert route_mode(False,True,False,modes)=="audio_only"
    assert route_mode(False,False,False,modes) is None
    assert not qualifies({"selected":29,"session_bootstrap_95":[.6,.9]})
    assert qualifies({"selected":30,"session_bootstrap_95":[.5,.9]})


def test_deployment_split_isolation():
    from pipeline import split_for_deployment
    rows=[{"session_id":str(s),"round":i} for s in range(40) for i in range(10)]
    parts=split_for_deployment(rows)
    groups=[{r["session_id"] for r in part} for part in parts]
    assert len(parts)==5 and all(groups)
    assert all(not (a&b) for i,a in enumerate(groups) for b in groups[i+1:])


def test_matched_random_baseline():
    from pipeline import matched_random_baseline
    rows=[{"session_id":"s","round":i+1,"truth":[1,2,3]} for i in range(10)]
    probs=np.zeros((10,6,4)); probs[:,:,0]=.6; probs[:,:,1]=.4
    selected=np.zeros(10,dtype=bool); selected[0]=True
    out=matched_random_baseline(rows,probs,selected)
    assert out["selected_blocks"]==1
    assert .40<out["random_round_and_face_mean"]<.60


def test_corrected_truth_excluded_by_default(tmp_path):
    import json
    from pipeline import load,VERSION
    row={"id":"a","session_id":"s","round":1,"started_ns":1,"stopped_ns":2,
         "locked_ns":3,"revealed_ns":4,"feature_version":VERSION,"features":[0]*27,
         "truth":[1,2,3],"truth_audit":[]}
    path=tmp_path/"data.jsonl"
    path.write_text(json.dumps(row)+"\n"+json.dumps({**row,"id":"b","truth_audit":[{"new_truth":[1,2,3]}]}))
    assert [r["id"] for r in load(path)]==["a"]


def test_cycle_labels_require_review(tmp_path):
    import json
    from pipeline import load,CYCLE_VERSION
    row={"id":"a","session_id":"s","round":1,"started_ns":1,"stopped_ns":2,
         "locked_ns":3,"revealed_ns":4,"feature_version":CYCLE_VERSION,"features":[0]*27,
         "truth":[1,2,3],"environment":{"label_source":"auto_pips"}}
    verified={**row,"id":"b","truth":[2,3,4],"environment":{"label_source":"manual_verified",
        "original_label_source":"auto_pips","verified_at_epoch_ms":100},
        "truth_audit":[{"previous_truth":[1,2,3],"new_truth":[2,3,4]}]}
    invalid={**row,"id":"c","environment":{"cycle_invalid":True}}
    path=tmp_path/"cycle.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (row,verified,invalid)))
    assert [r["id"] for r in load(path)]==["b"]
    assert [r["id"] for r in load(path,allow_auto_labels=True)]==["a","b"]
