"""Fail-closed flange-only assembly in an ISOLATED derived USD stage.

The stock scene disables contact/visibility of factory gripper but keeps all
factory gripper rigid-body masses. For a flange-mounted peg diagnostic ONLY,
this disables the complete, known gripper articulation branch using USD
active overrides. It MUST NOT be used on Stage0/main sources or for PPO
without a successful follow-on physics audit.
"""
from __future__ import annotations

DEACTIVATE_BODIES = (
    'fr3_hand', 'fr3_leftfinger', 'fr3_rightfinger', 'fr3_hand_tcp'
)
EXPECTED_JOINTS = (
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
    joint_paths=[robot_root+'/'+n for n,_,_,_ in EXPECTED_JOINTS]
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
    for relative,b0,b1,kind in EXPECTED_JOINTS:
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
