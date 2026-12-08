"""54D overlay: old legal core42 + new 6D geometry + 6D Oblique cues.
All new features use pixels, frame counter, fixed calibration and encoder FK only.
"""
import numpy as np
from rgbd_geometry import observe
from active_visual_features import cues_from_rgbd
from relative_obs import SCHEMA
XY_SCALE_M=.002
def pack(core,w,o,R,previous_frame):
    rgb,depth,K,frame=w
    fresh=previous_frame is None or int(frame)>int(previous_frame)
    e=observe(rgb[...,:3],depth,K,fresh=fresh)
    v=np.zeros(6,dtype=np.float32)
    if e.get('valid'):
        R=np.asarray(R,float)
        if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5):raise ValueError('GEOMETRY_BAD_ROTATION')
        xy=R@np.asarray(e['entry_error_cv_m'],float)
        rot=R@np.asarray(e['rotation_error_cv'],float)
        v[:5]=np.clip([xy[0]/XY_SCALE_M,xy[1]/XY_SCALE_M,rot[0]/.05,rot[1]/.05,e['gap_proxy_m']/.04],-1,1)
        if not np.isfinite(v).all():raise ValueError('GEOMETRY_NONFINITE')
        v[5]=1
        e.update(entry_error_B_m=xy.tolist(),rotation_error_B=rot.tolist())
    out=np.r_[np.asarray(core,np.float32),v,cues_from_rgbd(o[0],o[1])].astype(np.float32)
    if out.shape!=(54,) or not np.isfinite(out).all():raise ValueError('GEOMETRY_OBS54_INVALID')
    return out,e,int(frame) if previous_frame is None else max(int(frame),int(previous_frame))
