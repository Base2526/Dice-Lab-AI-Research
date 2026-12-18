import argparse,json
import numpy as np
from pipeline import FEATURES,VERSION
p=argparse.ArgumentParser()
p.add_argument("output"); p.add_argument("--sessions",type=int,default=100)
a=p.parse_args()
rng=np.random.default_rng(42)
with open(a.output,"w") as f:
    for s in range(a.sessions):
        for j in range(10):
            t=(s*10+j+1)*10_000_000_000
            r={"id":f"demo-{s}-{j}","session_id":f"demo-{s}","round":j+1,
               "started_ns":t,"stopped_ns":t+1_000_000_000,"locked_ns":t+1_000_000_001,
               "revealed_ns":t+2_000_000_000,"feature_version":VERSION,
               "features":rng.normal(size=len(FEATURES)).tolist(),"quality_ok":True,
               "truth":rng.integers(1,7,3).tolist(),"demo":True,
               "environment":{"noise_category":["quiet","moderate","loud"][s%3],
                   "visual_good":True,"audio_good":True,"sync_ok":True}}
            f.write(json.dumps(r)+"\n")
