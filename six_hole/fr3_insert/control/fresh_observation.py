"""Pure encoder; only RGB-D/FK-derived estimates and encoder measurements."""
import numpy as np
OBS_DIM=30
SCHEMA="FR3_FRESH_NEARHOLE30_V1"
WRIST_VALID=23
MEMORY_VALID=28

def encode(absolute54,nominal_tip,new_geometry,memory):
    x=np.asarray(absolute54,dtype=np.float32); p=np.asarray(nominal_tip,float)
    if x.shape!=(54,) or p.shape!=(3,) or not np.isfinite(x).all() or not np.isfinite(p).all():raise ValueError("INVALID_INPUT")
    y=np.zeros(OBS_DIM,np.float32); y[:14]=x[:14]
    if x[32]>.5:
        r=x[14:17].astype(float)*.1-p
        y[14:17]=np.clip(r/np.array([.1,.1,.04]),-2,2);y[17]=1
    if new_geometry.get('valid'):
        e=np.asarray(new_geometry['entry_error_B_m'],float); r=np.asarray(new_geometry['rotation_error_B'],float)
        if e.shape!=(3,) or r.shape!=(3,) or not np.isfinite(np.r_[e,r,float(new_geometry['gap_proxy_m'])]).all():raise ValueError('INVALID_WRIST')
        y[18:23]=np.clip([e[0]/.002,e[1]/.002,r[0]/.05,r[1]/.05,float(new_geometry['gap_proxy_m'])/.04],-2,2);y[23]=1
    if memory.get('valid'):
        e=np.asarray(memory['entry_error_B_m'],float);r=np.asarray(memory['rotation_error_B'],float);age=float(memory['age_frames'])
        if e.shape!=(3,) or r.shape!=(3,) or age<0 or not np.isfinite(np.r_[e,r,age]).all():raise ValueError('INVALID_MEMORY')
        y[24:28]=np.clip([e[0]/.002,e[1]/.002,r[0]/.05,r[1]/.05],-2,2);y[28]=1;y[29]=min(age/1200,1)
    if not np.isfinite(y).all():raise ValueError('NONFINITE_OBSERVATION')
    return y
