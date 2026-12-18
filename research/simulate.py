"""Illustrative MuJoCo simulation. It has no access to the hidden real dice."""
import argparse,json,math
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

def xml():
    walls=''.join(f'<geom type="box" pos="{x} {y} .09" size="{sx} {sy} .09" mass="0"/>' for x,y,sx,sy in
                  [(0.105,0,.005,.11),(-.105,0,.005,.11),(0,.105,.1,.005),(0,-.105,.1,.005)])
    dice=''.join(f'<body name="die{i}" pos="0 0 .04"><freejoint name="j{i}"/>'
                 '<geom type="box" size=".012 .012 .012" mass=".008" friction=".5 .01 .001"/></body>' for i in range(3))
    return f'''<mujoco><option timestep=".002" gravity="0 0 -9.81"/>
    <default><geom friction=".5 .01 .001" solref=".01 1"/></default>
    <worldbody><geom type="plane" size="1 1 .1"/>
    <body name="cup" mocap="true">{walls}<geom type="box" pos="0 0 .18" size=".11 .11 .005"/></body>
    {dice}</worldbody></mujoco>'''

def run(trials=128,seed=42,amplitude=.035):
    m=mujoco.MjModel.from_xml_string(xml()); rng=np.random.default_rng(seed)
    counts=np.zeros((3,6),dtype=int)
    normals=np.array([[0,0,1],[1,0,0],[0,1,0],[0,-1,0],[-1,0,0],[0,0,-1]])
    for trial in range(trials):
        d=mujoco.MjData(m)
        for i,(x,y) in enumerate([(-.042,0),(.042,0),(0,.045)]):
            q=m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f"j{i}")]
            d.qpos[q:q+3]=[x,y,.025+rng.random()*.02]
            quat=Rotation.random(random_state=rng).as_quat()
            d.qpos[q+3:q+7]=[quat[3],*quat[:3]]
        phase=rng.random()*2*math.pi
        for step in range(1500):
            t=step*m.opt.timestep
            # Motion is an assumed input, not a reconstruction of the camera footage.
            envelope=min(1.,max(0.,(1.7-t)*4))
            d.mocap_pos[0]=[amplitude*envelope*math.sin(15*t+phase),
                amplitude*.5*envelope*math.cos(12*t+phase),0]
            mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        for i in range(3):
            body=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f"die{i}")
            rot=d.xmat[body].reshape(3,3)
            face=int(np.argmax((rot@normals.T)[2,:]))
            counts[i,face]+=1
    return {"label":"SIMULATION ONLY","seed":seed,"trials":trials,"assumed_amplitude_m":amplitude,
            "face_counts_by_die":counts.tolist(),"pooled_face_fractions":(counts.sum(axis=0)/(3*trials)).tolist(),
            "limitations":"Assumed initial states and contact parameters. Not real hidden-dice probabilities."}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trials",type=int,default=128);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--amplitude",type=float,default=.035)
    a=p.parse_args()
    if a.trials<1: p.error("trials must be positive")
    print(json.dumps(run(a.trials,a.seed,a.amplitude),indent=2))
