import json
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("flatbuffers")
pytest.importorskip("tflite")
pytest.importorskip("ai_edge_litert")
from export_litert import build_model, verify_and_fixture
from pipeline import FEATURES, VERSION, load


def example_model(modality):
    rng=np.random.default_rng(7)
    n=len(FEATURES)
    heads=[{"mean":rng.normal(size=n).tolist(), "scale":rng.uniform(.5,2,size=n).tolist(),
            "weights":rng.normal(size=(4,n)).tolist(), "bias":rng.normal(size=4).tolist(),
            "classes":[0,1,2,3], "temperature":1.2} for _ in range(6)]
    return {"feature_version":VERSION,"features":FEATURES,"modality":modality,"heads":heads}


@pytest.mark.parametrize("modality",["fusion","image_only","audio_only"])
def test_litert_parity(modality):
    m=example_model(modality)
    assert len(verify_and_fixture(m,build_model(m)))==3


def test_mixed_feature_versions_require_separation(tmp_path):
    row={"id":"a","session_id":"s","round":1,"started_ns":1,"stopped_ns":2,
         "locked_ns":3,"revealed_ns":4,"feature_version":VERSION,"features":[0]*27,"truth":[1,2,3]}
    p=tmp_path/"mixed.jsonl"
    p.write_text(json.dumps(row)+"\n"+json.dumps({**row,"id":"b","feature_version":"motion-audio-v2"}))
    with pytest.raises(ValueError,match="Mixed feature versions"): load(p)
    assert len(load(p,feature_version=VERSION))==1


def test_late_labels_are_excluded(tmp_path):
    row={"id":"a","session_id":"s","round":1,"started_ns":10,"stopped_ns":20,
         "locked_ns":30,"revealed_ns":40,"feature_version":VERSION,"features":[0]*27,"truth":[1,2,3]}
    p=tmp_path/"late.jsonl"
    p.write_text(json.dumps(row)+"\n"+json.dumps({**row,"id":"b","revealed_ns":1,
                 "environment":{"label_source":"manual_late"}}))
    assert [r["id"] for r in load(p)]==["a"]
