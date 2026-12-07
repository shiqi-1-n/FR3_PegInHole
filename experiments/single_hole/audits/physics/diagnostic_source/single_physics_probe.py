"""Isolated low-speed contact diagnostic; NOT PPO and NOT hardware code.
No changes to USD geometry, gains, physics dt, or frozen on-disk source.
Only instance-local travel bounds relaxed for bottom contact. No auto-reset.
"""
from contextlib import contextmanager
from dataclasses import replace
import json, math, os
import numpy as np
import torch

CASES={'bottom':0.,'rim':.003}
FORCE_CONTACT_N=.5
FORCE_STOP_N=10.
PENETRATION_LIMIT_MM=.5
CONTACT_BAND_MM=1.0
MAX_EXTRA_REFERENCE_MM=.30
MAX_CONTROLS=1250

@contextmanager
def scene_override(geom):
    original=geom.sample_episode
    dx=CASES[os.environ['FR3_PHYSICS_CASE']]
    def sample(seed):
        v=original(seed)
        v.update(hole_center_world_m=[float(geom.HOLE_BASE_WORLD[0]+dx),float(geom.HOLE_BASE_WORLD[1]),float(geom.HOLE_BASE_WORLD[2])],hole_xy_offset_m=[dx,0.],mount_xy_in_link8_m=[0.,0.],mount_roll_pitch_deg=[0.,0.])
        return v
    geom.sample_episode=sample
    try:yield
    finally:geom.sample_episode=original

def envelope(tip,axis,hole,r=.010,length=.040,depth=.030,bore=.0115):
    """Conservative analytic bound for cylinder vs nominal bore/planes.
    Not PhysX signed distance, contact-point separation, or internal solver substeps.
    """
    t=np.asarray(tip,float)-np.asarray(hole,float);a=np.asarray(axis,float)
    assert t.shape==a.shape==(3,) and np.isfinite(t).all() and np.isfinite(a).all() and abs(np.linalg.norm(a)-1)<1e-4
    a=a/np.linalg.norm(a);c=-float(a[2]);assert c>.95,'AXIS_TOO_TILTED'
    d=-float(t[2]);cap=r*math.sqrt(max(0.,1.-c*c));deep=d+cap;shallow=d-length*c-cap
    lo=max(0.,shallow);hi=min(depth,deep)
    rad=None
    if hi>=lo:
        # Infinite tilted cylinder cross-section bounds finite cylinder.
        rad=max(float(np.linalg.norm(t[:2]+a[:2]*(z-d)/c)) for z in (lo,hi))+r/c
    radial_excess=max(0.,rad-bore) if rad is not None else 0.
    # If any ring intersection is possible, depth beyond rim bounds vertical intrusion.
    rim_over=max(0.,min(deep,depth)) if radial_excess>0 else 0.
    return {'center_depth_mm':d*1000.,'deepest_cap_depth_mm':deep*1000.,'tip_radial_mm':float(np.linalg.norm(t[:2]))*1000.,'tilt_deg':math.degrees(math.acos(min(1.,c))), 'bottom_overlap_bound_mm':max(0.,deep-depth)*1000.,'bore_radial_excess_bound_mm':radial_excess*1000.,'rim_vertical_overlap_bound_mm':rim_over*1000.}

def finite_arr(v):
    a=np.asarray(v.detach().cpu().numpy(),dtype=float)
    if not np.isfinite(a).all():raise RuntimeError('NONFINITE_PHYSICS_SAMPLE')
    return a

def run_probe(u,stack,geom,root):
    from nominal_fr3_kinematics import quat_rot
    case=os.environ['FR3_PHYSICS_CASE'];expected='bottom' if case=='bottom' else 'wall';other='wall' if case=='bottom' else 'bottom'
    dt=float(u.cfg.sim.dt);dec=int(u.cfg.decimation)
    assert abs(dt-1/240)<1e-9 and dec==12,'PHYSICS_TIMING_DRIFT'
    assert abs(geom.HOLE_DEPTH_M-.030)<1e-9 and abs(geom.PEG_LENGTH_M-.040)<1e-9
    hole=np.asarray(u.episode_truth['hole_center_world_m'],float)
    assert np.allclose(hole,[.5+CASES[case],0,.4],atol=1e-9,rtol=0)
    assert np.allclose(u.episode_truth['mount_xy_in_link8_m'],0) and np.allclose(u.episode_truth['mount_roll_pitch_deg'],0)
    old=stack.action_cfg
    assert abs(old.no_wrist_safe_nominal_tip_z_B_m-(.4-.022))<1e-9
    # At 30mm depth nominal link8 is at z=.410m. Original workspace lower .414m
    # also needs temporary relaxation; leave XY and all other bounds untouched.
    if case=='bottom':stack.action_cfg=replace(old,no_wrist_safe_nominal_tip_z_B_m=.369,workspace_lower_B_m=(old.workspace_lower_B_m[0],old.workspace_lower_B_m[1],.408))
    result={'case':case,'diagnostic_only':True,'policy_rollout_steps':0,'training_updates':0,'private_scene':u.episode_truth,'scene_usd_checks':u.usd_checks,'physics_dt_s':dt,'decimation':dec,'control_dt_s':dt*dec,'fixed_z_action':-.5,'nominal_z_step_mm':.06,'thresholds':{'contact_N':FORCE_CONTACT_N,'force_stop_N':FORCE_STOP_N,'penetration_bound_mm':PENETRATION_LIMIT_MM,'contact_band_mm':CONTACT_BAND_MM,'extra_reference_mm':MAX_EXTRA_REFERENCE_MM},'original_floor_m':old.no_wrist_safe_nominal_tip_z_B_m,'diagnostic_floor_m':stack.action_cfg.no_wrist_safe_nominal_tip_z_B_m,'original_workspace_lower':list(old.workspace_lower_B_m),'diagnostic_workspace_lower':list(stack.action_cfg.workspace_lower_B_m),'sensor_scope':'link8 filtered net normal force vectors, not shape-resolved contacts or solver separation','sampling_scope':'one sample per 1/240 s simulation step; not internal solver iterations','first_expected_contact':None,'max_wall_N':0.,'max_bottom_N':0.,'max_net_N':0.,'max_bottom_overlap_bound_mm':0.,'max_bore_radial_excess_bound_mm':0.,'max_rim_vertical_overlap_bound_mm':0.,'max_deepest_cap_depth_mm':-100.,'max_abs_dq_rad_s':0.,'max_down_speed_mm_s':0.,'max_reference_depth_mm':-100.,'samples':0}
    def sample(control,sub,ref,prev):
        p=finite_arr(u.robot.data.body_link_pos_w[0,stack.end_id]);Q=finite_arr(u.robot.data.body_link_quat_w[0,stack.end_id]);R=quat_rot(Q)
        t=p+R@np.asarray(u.tip_link_local_m,float);a=R@np.asarray(u.axis_link_local,float)
        g=envelope(t,a,hole)
        q=finite_arr(u.robot.data.joint_pos[0,u.arm_ids]);dq=finite_arr(u.robot.data.joint_vel[0,u.arm_ids]);lo,hi=stack.model.soft_limits7().T
        # scene.update(dt) already advanced sensor timestamps; data access refreshes lazy sensor once.
        data=u.peg_contact_sensor.data;mat=finite_arr(data.force_matrix_w);net=finite_arr(data.net_forces_w)
        assert mat.shape==(1,1,2,3) and net.shape==(1,1,3),'CONTACT_SENSOR_SHAPE'
        vectors=mat[0,0];f={k:float(np.linalg.norm(vectors[i])) for i,k in enumerate(('wall','bottom'))};f['net']=float(np.linalg.norm(net[0,0]))
        speed=0. if prev is None else (prev[2]-t[2])*1000/dt
        return {'control':control,'substep':sub,'tip_world_m':t.tolist(),'axis_world':a.tolist(),'link8_pos_m':p.tolist(),'link8_quat_wxyz':Q.tolist(),'q7':q.tolist(),'dq7':dq.tolist(),'q_target7':list(stack.latch.target),'force_vectors_w_N':vectors.tolist(),'net_vector_w_N':net[0,0].tolist(),'forces_N':f,'reference_depth_mm':ref,'tip_down_speed_mm_s':float(speed),'tracking_rad':float(np.max(np.abs(q-np.asarray(stack.latch.target)))),'joint_limit_violation':bool(np.any(q<lo-.005) or np.any(q>hi+.005)),**g}
    def ref_depth():
        p,R=stack.model.fk_link8_B(np.asarray(stack.latch.target,float));t=p+R@np.asarray(stack.nominal_tip_offset_link8_m,float);return float((hole[2]-t[2])*1000)
    def update(r):
        for k in ('wall','bottom','net'):result['max_'+k+'_N']=max(result['max_'+k+'_N'],r['forces_N'][k])
        for k in ('bottom_overlap_bound_mm','bore_radial_excess_bound_mm','rim_vertical_overlap_bound_mm','deepest_cap_depth_mm','reference_depth_mm'):result['max_'+k]=max(result['max_'+k],r[k])
        result['max_abs_dq_rad_s']=max(result['max_abs_dq_rad_s'],max(abs(v) for v in r['dq7']));result['max_down_speed_mm_s']=max(result['max_down_speed_mm_s'],r['tip_down_speed_mm_s']);result['samples']+=1
    try:
        initial=sample(-1,-1,ref_depth(),None);result['initial']=initial
        assert -27<initial['center_depth_mm']<-23 and initial['tilt_deg']<.5 and max(initial['forces_N'].values())<.2,'INITIAL_PHYSICS_GEOMETRY_OR_CONTACT'
        assert (initial['tip_radial_mm']<.5 if case=='bottom' else 2.5<initial['tip_radial_mm']<3.5),'INITIAL_RADIAL_INVALID'
        prev=np.asarray(initial['tip_world_m']);stop='CONTROL_BUDGET';last=initial
        # Fixed diagnostic descent, no actor and no vision-driven directional correction.
        # Existing pre_physics uses settled observation only to compute its logged permit;
        # actual formal action contract has no wrist veto. Fixed base XY scale (XY=0).
        stack.eval_approach_spec={'variant':'E','xy_scale_mm':.09}
        action=torch.tensor([[0.,0.,-.5,0.,0.]],device=u.device)
        with (root/'physics_substeps.jsonl').open('x') as f:
            f.write(json.dumps(initial,allow_nan=False)+'\n')
            for j in range(MAX_CONTROLS):
                stack.pre_physics(action)
                if stack.last_decision['status']!='JOINT_TARGET_READY':stop='CONTROL_'+stack.last_decision['status'];break
                ref=ref_depth()
                for k in range(dec):
                    # No env.step: prevents reward/success termination and automatic reset.
                    u._apply_action();u.scene.write_data_to_sim();u.sim.step(render=False);u.scene.update(dt)
                    r=sample(j,k,ref,prev);prev=np.asarray(r['tip_world_m']);last=r;update(r)
                    f.write(json.dumps(r,allow_nan=False)+'\n')
                    if r['forces_N'][expected]>=FORCE_CONTACT_N and result['first_expected_contact'] is None:result['first_expected_contact']=r
                    if r['joint_limit_violation'] or r['tracking_rad']>.08 or max(abs(v) for v in r['dq7'])>1.5 or abs(r['tip_down_speed_mm_s'])>8.:stop='ENCODER_OR_SPEED_GUARD';break
                    if r['forces_N'][other]>=FORCE_CONTACT_N:stop='UNEXPECTED_FILTER_CONTACT';break
                    if (r['bottom_overlap_bound_mm']>PENETRATION_LIMIT_MM or (case=='bottom' and r['bore_radial_excess_bound_mm']>PENETRATION_LIMIT_MM) or (case=='rim' and r['rim_vertical_overlap_bound_mm']>PENETRATION_LIMIT_MM)):
                        stop='GEOMETRIC_BOUND_GUARD';break
                    if max(r['forces_N'].values())>=FORCE_STOP_N:stop='FORCE_GUARD';break
                    hit=result['first_expected_contact']
                    if hit is not None and ref-hit['reference_depth_mm']>=MAX_EXTRA_REFERENCE_MM:stop='BOUNDED_CONTACT_PROBE_COMPLETE';break
                    if ref> (30.8 if case=='bottom' else 1.):stop='REFERENCE_TRAVEL_GUARD';break
                if j%25==0:f.flush()
                if stop!='CONTROL_BUDGET':break
        result['stop_reason']=stop;result['last']=last
        hit=result['first_expected_contact'];target=30. if case=='bottom' else 0.
        result['expected_contact_near_surface']=bool(hit and abs(hit['deepest_cap_depth_mm']-target)<=CONTACT_BAND_MM)
        result['geometric_bounds_within_limit']=bool(result['max_bottom_overlap_bound_mm']<=PENETRATION_LIMIT_MM and (result['max_bore_radial_excess_bound_mm']<=PENETRATION_LIMIT_MM if case=='bottom' else result['max_rim_vertical_overlap_bound_mm']<=PENETRATION_LIMIT_MM))
        result['reference_reached_surface']=result['max_reference_depth_mm']>=target
        result['force_within_limit']=max(result['max_wall_N'],result['max_bottom_N'],result['max_net_N'])<=FORCE_STOP_N
        result['contact_response_candidate']=bool(result['expected_contact_near_surface'] and result['geometric_bounds_within_limit'] and result['reference_reached_surface'] and result['force_within_limit'] and stop=='BOUNDED_CONTACT_PROBE_COMPLETE')
        return result
    finally:stack.action_cfg=old
