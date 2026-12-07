"""Diagnostic only. Private audit values are never passed to Actor/IK.
No policy rollout; no training; never modifies original scene or E source files.
"""
import contextlib, copy, os
import numpy as np
import torch

SCENES={'base':([0.,0.],[0.,0.],[0.,0.]),
        'A_hole':([-.03,.03],[0.,0.],[0.,0.]),
        'B_mount':([0.,0.],[.004,-.004],[.8,-.8])}
PRIVATE=('episode_truth','tip_link_local_m','axis_link_local')

@contextlib.contextmanager
def scene_override(geom):
    # Only construction before PhysX starts. Same seed; one factor at a time.
    original=geom.sample_episode
    h,m,t=SCENES[os.environ['FR3_PERMISSION_CASE']]
    def sample(seed):
        v=original(seed);v.update(hole_center_world_m=[float(geom.HOLE_BASE_WORLD[0]+h[0]),float(geom.HOLE_BASE_WORLD[1]+h[1]),float(geom.HOLE_BASE_WORLD[2])],hole_xy_offset_m=list(h),mount_xy_in_link8_m=list(m),mount_roll_pitch_deg=list(t));return v
    geom.sample_episode=sample
    try:yield
    finally:geom.sample_episode=original

class Forbidden:
    def __init__(self,key):self.key=key
    def fail(self,*a,**kw):raise RuntimeError('PRIVATE_READ_IN_OBSERVE:'+self.key)
    __getitem__=__getattr__=__iter__=__len__=__bool__=__array__=__float__=fail

@contextlib.contextmanager
def replaced(u,values):
    old={k:getattr(u,k) for k in values}
    try:
        for k,v in values.items():setattr(u,k,v)
        yield
    finally:
        for k,v in old.items():setattr(u,k,v)

def install_observation_guard(stack):
    original=stack.observe;stack.permission_observe_checks=[]
    def guarded():
        # Mask direct private fields only while the actual observation code runs.
        before=stack._last_obs_step
        with replaced(stack.u,{k:Forbidden(k) for k in PRIVATE}):out=original()
        if before!=stack._last_obs_step:
            assert tuple(out.shape)==(1,30) and bool(torch.isfinite(out).all())
            stack.permission_observe_checks.append({'step':int(stack.step),'shape':list(out.shape),'raw_keys':sorted(stack.last_raw),'frame_ids':{n:int(c.frame[0].item()) for n,c in stack.u.rgbd_cameras.items()}})
        return out
    stack.observe=guarded

def read_camera_poses(camera,arr,pose):
    # Isaac Lab 2.3.1 Camera has no public get_world_poses(). The original
    # scene's live pose diagnostic uses _view.get_world_poses(usd=False).
    p,q=camera._view.get_world_poses(usd=False)
    actual=pose(arr(p[0]),arr(q[0]))
    # USD/OpenGL -> ROS optical: right-multiply by Rx(pi) in local frame.
    # This is a convention conversion of the SAME live pose, not a second
    # independent measurement. Cached sensor data may be stale.
    w,x,y,z=actual['q_wxyz']
    ros=pose(actual['p'],[-x,w,z,-y])
    metadata={'update_latest_camera_pose':bool(getattr(camera.cfg,'update_latest_camera_pose',False))}
    try:
        metadata.update(status='OK',pose=pose(arr(camera.data.pos_w[0]),arr(camera.data.quat_w_ros[0])))
    except Exception as exc:
        metadata.update(status='UNAVAILABLE',error=repr(exc))
    return actual,ros,metadata

def run_probe(u,stack,actor,x,deterministic_action,runtime,geom):
    from nominal_fr3_kinematics import quat_rot
    from formal_core import OBS_WHITELIST
    def arr(v):return np.asarray(v.detach().cpu().numpy() if hasattr(v,"detach") else v,dtype=float)
    def pose(p,q):
        p=np.asarray(p,float).reshape(3);q=np.asarray(q,float).reshape(4)
        assert np.isfinite(p).all() and np.isfinite(q).all() and abs(np.linalg.norm(q)-1)<1e-3
        return {'p':p.tolist(),'R':quat_rot(q).tolist(),'q_wxyz':q.tolist()}
    q=arr(u.robot.data.joint_pos[0,u.arm_ids]);dq=arr(u.robot.data.joint_vel[0,u.arm_ids]);i=stack.end_id
    link=pose(arr(u.robot.data.body_link_pos_w[0,i]),arr(u.robot.data.body_link_quat_w[0,i]))
    cameras={}
    for name,c in u.rgbd_cameras.items():
        # Live Fabric pose as used by the existing diagnostic capture, no camera writes.
        actual,ros,sensor_metadata=read_camera_poses(c,arr,pose)
        R=np.asarray(link['R']);P=np.asarray(link['p'])
        cameras[name]={'fabric':actual,'ros':ros,'ros_source':'derived_from_live_fabric_opengl_not_independent','sensor_pose_metadata_only':sensor_metadata,'frame':int(c.frame[0].item()),'K':arr(c.data.intrinsic_matrices[0]).tolist(),'rgb_shape':list(c.data.output['rgb'][0].shape),'depth_shape':list(c.data.output['distance_to_image_plane'][0].shape)}
        if name=='wrist':cameras[name]['relative_to_link8']={'p':(R.T@(np.asarray(actual['p'])-P)).tolist(),'R':(R.T@np.asarray(actual['R'])).tolist()}
    assert set(stack.last_raw)<=OBS_WHITELIST and stack.last_raw['information_boundary']=='RGBD_STATIC_CALIB_ENCODERS_ONLY_NO_ORACLE'
    checks=stack.permission_observe_checks
    assert len(checks)>=2 and all(set(r['raw_keys'])<=OBS_WHITELIST for r in checks)
    assert all(len({r['frame_ids'][n] for r in checks})>=2 for n in cameras),'CAMERA_FRAMES_NOT_ADVANCING'
    # C: exact same input and same mutable control state. No simulation step.
    fields=('step','last_actor_action','last_decision','last_q_target','nominal_ff_max_abs_nm','nominal_ff_last')
    saved={k:copy.deepcopy(getattr(stack,k)) for k in fields}
    latch=copy.deepcopy(stack.latch.target);buffers={k:getattr(u,k).clone() for k in ('_ref','_bias','_pd_target')};effort=u.robot.data.joint_effort_target.clone()
    spec_before=getattr(stack,'eval_approach_spec',None)
    def restore():
        for k,v in saved.items():setattr(stack,k,copy.deepcopy(v))
        stack.latch.target=latch.copy()
        for k,v in buffers.items():setattr(u,k,v.clone())
        u.robot.set_joint_effort_target(effort.clone());stack.eval_approach_spec=spec_before
    def calc():
        ax,spec=runtime.approach_ablation(x.cpu().numpy().copy(),bool(stack.last_absolute_obs54[40]>.5),'E')
        stack.eval_approach_spec=spec
        a=deterministic_action(actor,torch.as_tensor(ax,dtype=x.dtype,device=x.device))
        stack.pre_physics(a)
        return {'actor_obs30':ax.tolist(),'action5':arr(a[0]).tolist(),'spec':spec,'decision':copy.deepcopy(stack.last_decision),'q_target7':list(stack.last_q_target),'pd_target7':arr(u._pd_target[0,u.arm_ids]).tolist(),'effort7':arr(u.robot.data.joint_effort_target[0,u.arm_ids]).tolist()}
    actor.eval(); truth=copy.deepcopy(u.episode_truth)
    altered=copy.deepcopy(truth);altered.update(hole_center_world_m=[.547,-.045,.4],hole_xy_offset_m=[.047,-.045],mount_xy_in_link8_m=[-.0049,.0049],mount_roll_pitch_deg=[-.95,.95])
    try:
        original=calc();restore()
        with replaced(u,{'episode_truth':altered,'tip_link_local_m':np.asarray(u.tip_link_local_m)+np.array([.004,-.004,.001]),'axis_link_local':np.array([.02,-.02,.9996])}):changed=calc()
        restore()
        with replaced(u,{k:Forbidden(k) for k in PRIVATE}):blocked=calc()
    finally:restore()
    assert original['decision']['status']=='JOINT_TARGET_READY','CONTROL_COUNTERFACTUAL_NOT_ACTUAL_IK'
    assert original==changed==blocked,'PRIVATE_COUNTERFACTUAL_CONTROL_DRIFT'
    assert np.array_equal(arr(u.robot.data.joint_pos[0,u.arm_ids]),q),'PHYSICS_ADVANCED_DURING_COUNTERFACTUAL'
    return {'case':os.environ['FR3_PERMISSION_CASE'],'diagnostic_only':True,'policy_rollout_steps':0,'training_updates':0,'private_scene':truth,'scene_usd_checks':u.usd_checks,'q7':q.tolist(),'dq7':dq.tolist(),'home_target':arr(u._phase1_curriculum_q).tolist(),'link8':link,'cameras':cameras,'wrist_config':u.wrist_camera_mount,'observation_checks':checks,'observation_whitelist':sorted(OBS_WHITELIST),'observation30_layout':{'q_dq':[0,14],'oblique':[14,18],'wrist':[18,24],'geometry_memory':[24,30]},'counterfactual':{'original':original,'changed_private':changed,'blocked_private':blocked,'changed_private_metadata':altered,'exact_match':True,'no_physics_step':True},'scope':'C tests actual observation path and one settled-home control state per scene, not arbitrary hidden simulator query elimination or all reachable states'}
