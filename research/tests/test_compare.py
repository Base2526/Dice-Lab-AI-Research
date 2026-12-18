import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_models import prepare
from pipeline import FEATURES


def test_phone_motion_is_optional_and_gated():
    row={"features":[1.0]*len(FEATURES),"truth":[1,2,3],"quality_ok":True,
         "environment":{"visual_good":True,"audio_good":True,"sync_ok":True,
                        "phone_accel_samples":10,"phone_accel_rms_m_s2":2,
                        "phone_gyro_samples":0}}
    rows,x=prepare([row],"phone_only")
    assert rows[0]["quality_ok"]
    assert x.shape==(1,len(FEATURES)+4)
    assert not x[0,:len(FEATURES)].any()
    rows,_=prepare([{**row,"environment":{}}],"fusion_phone")
    assert not rows[0]["quality_ok"]
