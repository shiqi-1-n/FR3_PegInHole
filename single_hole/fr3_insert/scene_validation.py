"""FR3 scene validation: final E inference implementation."""
from __future__ import annotations

# Physx Mass Ownership
import json
from pathlib import Path
import traceback
import numpy as np


def as_ndarray(obj):
    if hasattr(obj, 'detach'):
        obj=obj.detach()
    if hasattr(obj, 'cpu'):
        obj=obj.cpu()
    if hasattr(obj, 'numpy'):
        return np.asarray(obj.numpy())
    return np.asarray(obj)


def checked_mass_view(link_names, isaac_body_names, masses, coms):
    """Never guess PhysX link indices. Evidence uses matching ordered names."""
    if link_names is None:
        raise RuntimeError('MASS_AUDIT_PHYSX_LINK_NAMES_MISSING_NO_ORDER_GUESS')
    ln=list(map(str,link_names)); bn=list(map(str,isaac_body_names))
    if not ln or len(set(ln))!=len(ln) or ln!=bn:
        raise RuntimeError('MASS_AUDIT_LINK_NAME_ORDER_MISMATCH:'+str({'physx':ln,'isaac':bn}))
    ma=np.asarray(masses,dtype=float); co=np.asarray(coms,dtype=float)
    n=len(ln)
    if ma.shape!=(1,n):
        raise RuntimeError('MASS_AUDIT_MASSES_SHAPE_INVALID:'+str(ma.shape))
    if co.shape!=(1,n,7):
        raise RuntimeError('MASS_AUDIT_COMS_SHAPE_INVALID:'+str(co.shape))
    if not np.all(np.isfinite(ma)) or np.any(ma<0) or not np.all(np.isfinite(co)):
        raise RuntimeError('MASS_AUDIT_NONFINITE_OR_NEGATIVE_PHYSX_MASS_COM')
    # pose orientation format supplied by PhysX get_coms(); retain raw order,
    # do not silently reinterpret it as wxyz or as world-frame COM.
    return {
        'source': 'ROOT_PHYSX_VIEW_GET_MASSES_AND_GET_COMS_AFTER_SIM_INITIALIZATION',
        'physx_link_names_validated_in_order':ln,
        'each_body':[
            {'body':ln[i], 'physx_effective_mass_kg':float(ma[0,i]),
             'physx_com_pose_raw_7':co[0,i].tolist()}
            for i in range(n)],
        'total_physics_articulation_mass_kg':float(ma.sum()),
        'get_coms_pose_convention_not_inferred':True,
        'no_runtime_value_authorized_as_policy_or_controller_input':True,
    }


def collect(art):
    v=art.root_physx_view
    meta=getattr(v,'shared_metatype',None)
    names=getattr(meta,'link_names',None) if meta is not None else None
    mass_getter=getattr(v,'get_masses',None)
    com_getter=getattr(v,'get_coms',None)
    if not callable(mass_getter):
        raise RuntimeError('MASS_AUDIT_GET_MASSES_UNAVAILABLE')
    if not callable(com_getter):
        raise RuntimeError('MASS_AUDIT_GET_COMS_UNAVAILABLE')
    return checked_mass_view(names, art.body_names,
                as_ndarray(mass_getter()),as_ndarray(com_getter()))

# Flange Phase1A Contract
import math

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

# Flange Only Scene
DEACTIVATE_BODIES = (
    'fr3_hand', 'fr3_leftfinger', 'fr3_rightfinger', 'fr3_hand_tcp'
)
EXPECTED_GRIPPER_JOINTS = (
    ('fr3_link8/fr3_hand_joint', 'fr3_link8', 'fr3_hand', 'fixed'),
    ('fr3_hand/fr3_finger_joint1', 'fr3_hand', 'fr3_leftfinger', 'non_fixed'),
    ('fr3_hand/fr3_finger_joint2', 'fr3_hand', 'fr3_rightfinger', 'non_fixed'),
    ('fr3_hand/fr3_hand_tcp_joint', 'fr3_hand', 'fr3_hand_tcp', 'fixed'),
)


def _joint_properties(joint_prim):
    from pxr import UsdPhysics
    if not joint_prim.IsValid() or not joint_prim.IsA(UsdPhysics.Joint):
        raise RuntimeError('FLANGE_JOINT_MISSING_OR_NOT_PHYSICS_JOINT:'+str(joint_prim.GetPath()))
    joint=UsdPhysics.Joint(joint_prim)
    b0=[str(x) for x in joint.GetBody0Rel().GetTargets()]
    b1=[str(x) for x in joint.GetBody1Rel().GetTargets()]
    kind='fixed' if joint_prim.IsA(UsdPhysics.FixedJoint) else 'non_fixed'
    return b0,b1,kind


def _under(path,root):
    return path==root or path.startswith(root+'/')


def apply_flange_only(stage,robot_root,link8_path,peg_path,disabled):
    """Validate whole graph before writing ANY inactive opinions.

    Call after stock `deactivate_factory_gripper_colliders()` and before
    PhysX simulation starts. No physical truth or policy values are read.
    """
    from pxr import Usd,UsdPhysics
    if link8_path!=robot_root+'/fr3_link8':
        raise RuntimeError('FLANGE_LINK8_PATH_UNEXPECTED')
    if peg_path!=link8_path+'/ToolMount/PegCollider':
        raise RuntimeError('FLANGE_PEG_PATH_UNEXPECTED')
    roots=[robot_root+'/'+n for n in DEACTIVATE_BODIES]
    joint_paths=[robot_root+'/'+n for n,_,_,_ in EXPECTED_GRIPPER_JOINTS]
    for p in [robot_root,link8_path,peg_path]+roots+joint_paths:
        prim=stage.GetPrimAtPath(p)
        if not prim.IsValid() or not prim.IsActive():
            raise RuntimeError('FLANGE_EXPECTED_PRIM_ABSENT:'+p)
    if not stage.GetPrimAtPath(link8_path).HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('FLANGE_LINK8_NOT_RIGID_BODY')
    if stage.GetPrimAtPath(peg_path).HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('FLANGE_PEG_CANNOT_BE_INDEPENDENT_RIGID_BODY')
    if not stage.GetPrimAtPath(peg_path).HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError('FLANGE_PEG_COLLISION_MISSING')
    for root in roots[:3]:
        if not any(_under(str(p),root) for p in disabled):
            raise RuntimeError('FLANGE_STOCK_COLLISION_DISABLE_NOT_PROVEN:'+root)
    for relative,b0,b1,kind in EXPECTED_GRIPPER_JOINTS:
        prim=stage.GetPrimAtPath(robot_root+'/'+relative)
        actual0,actual1,k=_joint_properties(prim)
        if (actual0,actual1,k)!=([robot_root+'/'+b0],[robot_root+'/'+b1],kind):
            raise RuntimeError('FLANGE_JOINT_GRAPH_MISMATCH:'+relative+':'+str((actual0,actual1,k)))
    # Reject ANY unaccounted outside joint pointing into the removed subtree.
    # A joint inside a deleted body subtree is deactivated together with it.
    robot=stage.GetPrimAtPath(robot_root)
    for prim in Usd.PrimRange(robot):
        if prim.IsA(UsdPhysics.Joint):
            p=str(prim.GetPath())
            if p in joint_paths or any(_under(p,root) for root in roots):
                continue
            b0,b1,_=_joint_properties(prim)
            for target in b0+b1:
                if any(_under(target,root) for root in roots):
                    raise RuntimeError('FLANGE_EXTERNAL_JOINT_TARGETS_REMOVED_BODY:'+p)
    # All preconditions passed. Inactive opinions affect ONLY this derived
    # scene instance, never the referenced source fr3.usd asset.
    targets=[joint_paths[0]]+roots
    for path in targets:
        stage.GetPrimAtPath(path).SetActive(False)
    for path in targets:
        if stage.GetPrimAtPath(path).IsActive():
            raise RuntimeError('FLANGE_ACTIVE_OVERRIDE_NOT_APPLIED:'+path)
    if not stage.GetPrimAtPath(link8_path).IsActive() or not stage.GetPrimAtPath(peg_path).IsActive():
        raise RuntimeError('FLANGE_CRITICAL_LINK_OR_PEG_DEACTIVATED')
    return {
        'mode':'ISOLATED_FLANGE_ONLY_NO_PPO',
        'inactive_opinion_paths':targets,
        'target_dof_count_after_physx_init':7,
        'expected_remaining_arm_joint_names':[f'fr3_joint{i}' for i in range(1,8)],
        'expected_remaining_body_names':[f'fr3_link{i}' for i in range(9)],
        'origin_asset_modified':False,
        'no_kinematic_truth_or_oracle_control':True,
    }
