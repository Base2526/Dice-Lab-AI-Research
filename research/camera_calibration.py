"""Offline chessboard calibration for single or paired cameras."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def find_boards(directory, pattern):
    boards={}
    size=None
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() not in {".png",".jpg",".jpeg",".bmp"}:
            continue
        image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if image is None: continue
        current=(image.shape[1],image.shape[0])
        if size is not None and current!=size:
            raise ValueError("All images must have the same resolution")
        size=current
        ok,corners=cv2.findChessboardCornersSB(image,pattern)
        if ok: boards[path.stem]=corners.astype(np.float32)
    return boards,size


def intrinsic(objects, points, size):
    rms,k,dist,rv,tv=cv2.calibrateCamera(objects,points,size,None,None)
    errors=[]
    for obj,p,r,t in zip(objects,points,rv,tv):
        projected,_=cv2.projectPoints(obj,r,t,k,dist)
        errors.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1,2)-projected.reshape(-1,2))**2,axis=1)))))
    return {"rms_px":float(rms),"camera_matrix":k.tolist(),"distortion":dist.ravel().tolist(),
            "per_view_rms_px":errors},(k,dist)


def calibrate(left, size, pattern, square_mm, right=None):
    if not size or square_mm<=0 or min(pattern)<2:
        raise ValueError("Invalid image size, pattern or square size")
    names=sorted(set(left) if right is None else set(left)&set(right))
    if len(names)<3: raise ValueError("Need at least 3 detected views, preferably 10 or more")
    grid=np.zeros((pattern[0]*pattern[1],3),np.float32)
    grid[:,:2]=np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)*square_mm
    objects=[grid.copy() for _ in names]
    lp=[left[n] for n in names]
    l,lk=intrinsic(objects,lp,size)
    out={"format":"chessboard-calibration-v1","image_size_px":list(size),"pattern_inner_corners":list(pattern),
         "square_mm":square_mm,"views":names,"left":l}
    if right is not None:
        rp=[right[n] for n in names]
        r,rk=intrinsic(objects,rp,size)
        result=cv2.stereoCalibrate(objects,lp,rp,lk[0],lk[1],rk[0],rk[1],size,
                                   flags=cv2.CALIB_FIX_INTRINSIC)
        rms,_,_,_,_,rot,trans,essential,fundamental=result
        out["right"]=r
        out["stereo"]={"rms_px":float(rms),"rotation":rot.tolist(),"translation_mm":trans.ravel().tolist(),
                       "essential":essential.tolist(),"fundamental":fundamental.tolist()}
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--left",required=True,help="Image directory")
    p.add_argument("--right",help="Paired image directory, matching filename stems")
    p.add_argument("--cols",type=int,required=True,help="Inner corners horizontally")
    p.add_argument("--rows",type=int,required=True,help="Inner corners vertically")
    p.add_argument("--square-mm",type=float,required=True)
    p.add_argument("--out",default="camera-calibration.json")
    a=p.parse_args()
    pattern=(a.cols,a.rows)
    left,size=find_boards(a.left,pattern)
    right=None
    if a.right:
        right,rs=find_boards(a.right,pattern)
        if size!=rs: raise ValueError("Stereo images must have the same resolution")
    result=calibrate(left,size,pattern,a.square_mm,right)
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(f"Saved {len(result['views'])} views to {a.out}")


if __name__=="__main__": main()
