"""Export an illustrative MuJoCo trajectory for the Android replay viewer."""
import argparse,json,math
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from simulate import xml

def replay(seed=42):
    rng=np.random.default_rng(seed)
    m=mujoco.MjModel.from_xml_string(xml()); d=mujoco.MjData(m)
    for i,(x,y) in enumerate([(-.042,0),(.042,0),(0,.045)]):
        q=m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f"j{i}")]
        d.qpos[q:q+3]=[x,y,.03+rng.random()*.02]
        quat=Rotation.random(random_state=rng).as_quat()
        d.qpos[q+3:q+7]=[quat[3],*quat[:3]]
    ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f"die{i}") for i in range(3)]
    frames=[]
    for step in range(1500):
        t=step*m.opt.timestep
        e=min(1.,max(0.,(1.7-t)*4))
        d.mocap_pos[0]=[.035*e*math.sin(15*t),.0175*e*math.cos(12*t),0]
        mujoco.mj_step(m,d)
        if step%12==0:
            frames.append([{"pos":d.xpos[i].tolist(),"rot":d.xmat[i].reshape(9).tolist()} for i in ids])
    return {"label":"SIMULATION ONLY","seed":seed,"frame_seconds":.024,"frames":frames}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output");p.add_argument("--seed",type=int,default=42);a=p.parse_args()
    with open(a.output,"w") as f: json.dump(replay(a.seed),f,separators=(",",":"))
