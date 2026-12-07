"""Legal encoder, no simulation or scoring imports."""
import numpy as np
OBS_DIM=58
SCHEMA='FR3_NEARHOLE_RGBD58_V1_DEPTH_RELATIVE_MEMORY_XY'
XY_SCALE_M=.002
AGE_SCALE_FRAMES=1200.
def append_memory(relative54, memory):
    x=np.asarray(relative54,dtype=np.float32)
    if x.shape!=(54,) or not np.isfinite(x).all():raise ValueError('BAD_BASE54')
    tail=np.zeros(4,np.float32)
    if memory.get('valid',False):
        e=np.asarray(memory['entry_error_B_m'],float);age=float(memory['age_frames'])
        if e.shape!=(3,) or not np.isfinite(e).all() or not np.isfinite(age) or age<0:raise ValueError('BAD_MEMORY')
        tail[:2]=np.clip(e[:2]/XY_SCALE_M,-2.,2.)
        tail[2]=1.;tail[3]=min(age/AGE_SCALE_FRAMES,1.)
    return np.concatenate((x,tail))

def expand_parent(state):
    import torch
    out={k:v.clone() for k,v in state.items()}
    for key in ('actor.0.weight','critic.0.weight'):
        v=out[key]
        if v.ndim!=2 or v.shape[1]!=54:raise ValueError('BAD_PARENT_FIRST_LAYER')
        out[key]=torch.cat([v,v.new_zeros((v.shape[0],4))],dim=1)
    return out
