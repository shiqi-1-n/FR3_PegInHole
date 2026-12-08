"""Private simulation evidence ONLY. Results never feed PPO reward, done, reset,
IK or controls. Missing evidence produces None; logging never chooses actions.
"""
import numpy as np
from nominal_fr3_kinematics import quat_rot

def collect_private_evidence(u, end_id):
    try:
        p=u.robot.data.body_link_pos_w[0,end_id].detach().cpu().numpy().astype(float)
        r=quat_rot(u.robot.data.body_link_quat_w[0,end_id].detach().cpu().numpy().astype(float))
        tip=p+r@np.asarray(u.tip_link_local_m,float)
        axis=r@np.asarray(u.axis_link_local,float)
        hole=np.asarray(u.episode_truth['hole_center_world_m'],float)
        depth=float(hole[2]-tip[2]); radial=float(np.linalg.norm((tip-hole)[:2]))
        tilt=float(np.degrees(np.arccos(np.clip(-axis[2],-1,1))))
        if not np.isfinite([depth,radial,tilt]).all(): raise ValueError('NONFINITE')
        g={'depth_m':depth,'radial_m':radial,'tilt_deg':tilt}
        result={'geometry_private':g,'tip_world_private_m':tip.tolist(),'hole_world_private_m':hole.tolist()}
    except Exception as exc:
        result={'geometry_private':{},'evaluation_error':repr(exc)}
    try: result['contact_physx_sensor']=u.sample_peg_contact_forces()
    except Exception as exc: result['contact_physx_sensor']={};result['contact_evaluation_error']=repr(exc)
    return result
