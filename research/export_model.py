"""Validate the Android model contract and write a reference inference fixture."""
import argparse,json
from pathlib import Path
import numpy as np
from pipeline import FEATURES,SUPPORTED_VERSIONS,predict
p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("--fixture",default="parity.json")
a=p.parse_args()
m=json.loads(Path(a.model).read_text())
assert m["feature_version"] in SUPPORTED_VERSIONS and m["features"]==FEATURES and len(m["heads"])==6
for h in m["heads"]:
    assert h["classes"]==[0,1,2,3] and np.shape(h["weights"])==(4,len(FEATURES))
    assert len(h["mean"])==len(FEATURES) and min(h["scale"])>0 and h["temperature"]>0
x=np.zeros((1,len(FEATURES)))
Path(a.fixture).write_text(json.dumps({"features":x[0].tolist(),
    "count_probabilities":predict(m["heads"],x)[0].tolist(),"synthetic_model":m["synthetic"]},indent=2))
print("Model contract valid; reference fixture written")
