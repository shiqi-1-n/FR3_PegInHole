"""One-time, read-only environment contract, no controller, no Actor truth.

The mass inspection is a *startup architecture* assertion, not an online
feature or force term. Runtime PPO never receives PhysX mass truth.
"""
from __future__ import annotations
import math
from physx_mass_ownership import collect

EXPECTED_JOINTS=[f'fr3_joint{i}' for i in range(1,8)]
EXPECTED_BODIES={f'fr3_link{i}' for i in range(9)}
MASS_AUDITED_KG=18.435476106591523


def validate_flange_for_phase1a(u):
    robot=u.robot
    joints=list(map(str,robot.joint_names))
    bodies=list(map(str,robot.body_names))
    if not bool(robot.is_fixed_base) or int(robot.num_joints)!=7 or joints!=EXPECTED_JOINTS:
        raise RuntimeError('FLANGE_PPO_7DOF_ORDER_OR_BASE_MISMATCH')
    if len(bodies)!=9 or len(set(bodies))!=9 or set(bodies)!=EXPECTED_BODIES:
        raise RuntimeError('FLANGE_PPO_PHYSX_BODY_SET_INVALID')
    if getattr(u,'flange_surgery_report',None) is None:
        raise RuntimeError('FLANGE_PPO_SCENE_SURGERY_NOT_RECORDED')
    if getattr(u,'peg_contact_sensor',None) is None:
        raise RuntimeError('FLANGE_PPO_REAL_CONTACT_SENSOR_MISSING')
    cams=getattr(u,'rgbd_cameras',{})
    if set(cams)!={'top','oblique','wrist'}:
        raise RuntimeError('FLANGE_PPO_RGBD_SENSORS_MISSING')
    s=collect(robot) # names, masses and COM read ONCE on init, not in Actor/IK
    m=float(s['total_physics_articulation_mass_kg'])
    if not math.isfinite(m) or abs(m-MASS_AUDITED_KG)>.005:
        raise RuntimeError('FLANGE_PPO_PHYSX_MASS_NOT_MATCHED_TO_VERIFIED_HOLD:'+str(m))
    return {'status':'FLANGE_PPO_7DOF_TOPOLOGY_MASS_CAM_CONTACT_PASS',
            'joint_names':joints,'body_names':bodies,'physx_mass_kg':m,
            'verified_hold_mass_reference_kg':MASS_AUDITED_KG,
            'physics_mass_not_exposed_to_policy':True,
            'collision_success_certification':False}
