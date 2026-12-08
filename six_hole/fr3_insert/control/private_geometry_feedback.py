"""Private simulator reward/diagnostic only. Never import in observation or IK.
Fixed vertical hole design, cylinder conservative projected envelope.
This is a geometric/force training proxy, not independent penetration certification.
"""
import numpy as np
TARGET_M=.020
HOLD_STEPS=4
R_PEG=.010; R_HOLE=.0115

def geometry(tip,axis,hole):
    t,a,c=map(lambda v:np.asarray(v,float),(tip,axis,hole))
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (t,a,c)) or np.linalg.norm(a)<.9:raise ValueError('PRIVATE_GEOMETRY_INVALID')
    a=a/np.linalg.norm(a); n=np.array([0.,0.,-1.]); cosine=float(a@n)
    if cosine<.5:raise ValueError('PRIVATE_AXIS_UNSAFE')
    depth=float((t-c)@n); inter=t+((c-t)@n)/cosine*a
    entry=float(np.linalg.norm((inter-c)[:2])); tip_r=float(np.linalg.norm((t-c)[:2])); tilt=float(np.arccos(np.clip(cosine,-1,1)))
    sweep=max(entry,tip_r) + R_PEG/cosine if depth>0 else entry+R_PEG/cosine
    return dict(depth_m=depth,entry_radial_m=entry,tip_radial_m=tip_r,tilt_rad=tilt,sweep_radius_m=sweep,clearance_m=R_HOLE-sweep)

def candidate(g,unsafe,speed):
    return bool(not unsafe and TARGET_M<=g['depth_m']<=.030 and g['clearance_m']>=0 and speed<=.03)
