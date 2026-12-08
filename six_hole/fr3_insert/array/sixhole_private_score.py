"""Private evaluator only. This file is not imported by legal perception or IK."""
import numpy as np
from private_geometry_feedback import geometry,candidate,HOLD_STEPS

def score(tip,axis,holes,target_id,force,reasons,dqmax,previous_hold,step,horizon):
    if len(holes)!=6 or target_id not in range(1,7):raise ValueError('PRIVATE_TARGET_SCHEMA')
    f=np.asarray([force[k] for k in ('plate_peak_N','pedestal_peak_N','link8_net_peak_N')],float)
    if not np.isfinite(f).all() or np.any(f<0):raise ValueError('PRIVATE_CONTACT_SCHEMA')
    reasons=list(reasons)
    if f[0]>=.5:reasons.append('WHOLE_PLATE_CONTACT_ABORT')
    if f[1]>=.5:reasons.append('PEDESTAL_CONTACT_ABORT')
    if f[2]>=10.:reasons.append('CONTACT_NET_FORCE_ABORT')
    gs=[geometry(tip,axis,h) for h in holes];g=gs[target_id-1]
    wrong=[i+1 for i,v in enumerate(gs) if i+1!=target_id and v['depth_m']>=.020 and v['clearance_m']>=0]
    hold=previous_hold+1 if candidate(g,bool(reasons or wrong),dqmax) else 0
    success=hold>=HOLD_STEPS;done=bool(reasons or wrong or success or step>=horizon)
    reason='ENCODER_OR_CONTACT_SAFETY_STOP' if reasons else 'WRONG_HOLE_INSERTION' if wrong else 'GEOMETRY_FORCE_HOLD_CANDIDATE' if success else 'TASK_HORIZON_FAILURE' if done else 'RUNNING'
    return dict(reasons=reasons,geometry=g,all_geometry=gs,wrong=wrong,hold=hold,success=success,done=done,reason=reason)
