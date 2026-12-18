import sys
from pathlib import Path
import pytest
import numpy as np
cv2=pytest.importorskip("cv2")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from camera_calibration import calibrate


def test_stereo_calibration_on_synthetic_projections():
    pattern=(7,5); square=24.
    grid=np.zeros((pattern[0]*pattern[1],3),np.float32)
    grid[:,:2]=np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)*square
    k=np.array([[800.,0,320],[0,800.,240],[0,0,1.]])
    dist=np.zeros(5)
    left={}; right={}
    for i in range(10):
        rot=np.array([.1*np.sin(i),.15*np.cos(i*.8),.04*i])
        tr=np.array([-65.+i*7,-40.+i*3,650.+i*15])
        left[str(i)]=cv2.projectPoints(grid,rot,tr,k,dist)[0].astype(np.float32)
        right[str(i)]=cv2.projectPoints(grid,rot,tr+np.array([-80.,0.,0.]),k,dist)[0].astype(np.float32)
    result=calibrate(left,(640,480),pattern,square,right)
    assert result["left"]["rms_px"]<.01
    assert result["stereo"]["rms_px"]<.01
    assert abs(result["stereo"]["translation_mm"][0]+80)<1
