"""Strict sensor-only PPO runtime. Private scene evidence is write-only logging."""
from __future__ import annotations
import json, math, time, os
import numpy as np
import torch
from pathlib import Path
from nominal_fr3_kinematics import NominalFR3Model,quat_rot
from nominal_ik_bridge import solve_action5_to_joints,IKConfig
from action_contract import ActionConfig
from legal_training_reward import LegalReward, FIXED_HOME_Q7
from evaluation_sidecar import collect_private_evidence
from legal_global_fusion import FixedTopFallback
from active_visual_features import OBS_DIM, pack_obs
from formal_core import StaticCalibration,LegalActorBuilder,AcceptedTargetLatch
from unified_observation import UnifiedObservationV01
from phase1a_nominal_gravity import (NominalGravityModel,read_static_usd_masses,
                                    nominal_tool_tip_offset,validate_joint_ff)

CHAIN_HASH='c72ca816d558caa2645c8fdd62aea06ff01d590be298ec91b6c3637676884593'


def _rot_quat_Gf(q):
    """Convert pxr.Gf.Quatd/Quatf to matrix via audited wxyz math.

    Gf.Rotation has no GetMatrix() method.  This helper consumes only
    the supplied fixed nominal quaternion, never online private truth.
    """
    v = q.GetImaginary()
    return quat_rot([float(q.GetReal()), float(v[0]), float(v[1]), float(v[2])])

class FormalStack:
    def __init__(self,u, geom, constants, args):
        import hashlib
        from pxr import Gf
        self.u=u;self.geom=geom;self.constants=constants;self.args=args
        base_ids,_=u.robot.find_bodies('fr3_link0')
        if len(base_ids)!=1 or len(u.link8_ids)!=1:
            raise RuntimeError('FORMAL_LINK0_LINK8_PHYSICS_IDS_INVALID')
        self.base_id=int(base_ids[0])
        self.end_id=int(u.link8_ids[0])
        source=Path('/eno/formal/src/verified_nominal_chain.json')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=CHAIN_HASH:
            raise RuntimeError('FROZEN_FR3_CHAIN_SHA_MISMATCH')
        names=[u.robot.joint_names[int(i)] for i in u.arm_ids]
        if names != [f'fr3_joint{i}' for i in range(1,8)]:raise RuntimeError('FORMAL_JOINT_ORDER_MISMATCH')
        soft=u.robot.data.soft_joint_pos_limits[0,u.arm_ids].detach().cpu().numpy()
        self.model=NominalFR3Model(json.loads(source.read_text()),soft)
        self.observer=UnifiedObservationV01(oblique_eye_world_m=constants['ob_eye'],
            oblique_look_at_world_m=constants['ob_target'],oblique_plane_z_m=float(geom.HOLE_BASE_WORLD[2]),
            wrist_period_steps=1)
        # link0/world mounting: scene robot root declared at (0,0,0), identity.
        # No body pose from PhysX or hidden camera metadata enters calibration.
        from nominal_wrist_axis_prior import StaticWristMount
        self.static_mount=StaticWristMount()
        c=StaticCalibration(tuple(map(tuple,np.eye(3))), (0.,0.,0.),
                            tuple(map(tuple,self.static_mount.R_link8_cv)))
        self.actor_builder=LegalActorBuilder(c,self.model)
        self.global_fallback=FixedTopFallback(
            constants['top_eye'], constants['top_target'], float(geom.HOLE_BASE_WORLD[2]))
        self.last_global_diagnostic={'source':'NOT_OBSERVED'}
        self.latch=AcceptedTargetLatch()
        self.reward=LegalReward()
        # Fixed task workspace, anchored in ROBOT BASE / known robot design, never
        # in per-episode hidden hole pose. Limit is generous enough for ±50mm XY.
        self.action_cfg=ActionConfig(max_xy_step_m=.0006,max_z_step_m=.0004,
            max_tilt_step_rad=.0015,
            workspace_lower_B_m=(.25,-.16,.414),workspace_upper_B_m=(.78,.16,.88),
            no_wrist_safe_nominal_tip_z_B_m=float(geom.HOLE_BASE_WORLD[2]-.023))
        self.ik_cfg=IKConfig(max_joint_step_rad=.012,soft_limit_margin_rad=.035,
            damping=.025,max_position_error_m=.003,max_tilt_error_rad=.012,
            max_condition_number=300.)
        # The original second-gen scene derives nominal peg direction from
        # the STATIC FR3 USD link8 transform.  Reuse that same fixed direction
        # from the wrist mount metadata; it has no per-episode mount truth.
        nominal_down=np.array([0.,0.,1.],dtype=float)
        if (nominal_down.shape!=(3,) or not np.isfinite(nominal_down).all()
                or not (0.999 < np.linalg.norm(nominal_down) < 1.001)):
            raise RuntimeError('NOMINAL_PEG_DIRECTION_STATIC_USD_INVALID')
        self.nominal_q=Gf.Rotation(
            Gf.Vec3d(0.,0.,-1.),
            Gf.Vec3d(*[float(a) for a in nominal_down])).GetQuat()
        self.nominal_R=_rot_quat_Gf(self.nominal_q)
        if np.linalg.norm(self.nominal_R@np.array([0.,0.,-1.])-nominal_down)>1e-6:
            raise RuntimeError('NOMINAL_PEG_DIRECTION_NOT_VALID')
        # Exactly the same robot home, independent of actual hole, mount and seed.
        # Offline nominal FK: tip at (0.500001, 0, 0.425019) m, vertical.
        # The 10cm x 10cm workspace center is a known design constant only.
        q_reset=np.asarray(FIXED_HOME_Q7,dtype=float)
        if np.any(q_reset < soft[:,0]+.035) or np.any(q_reset > soft[:,1]-.035):
            raise RuntimeError('LEGAL_FIXED_HOME_OUTSIDE_JOINT_LIMITS')
        u._phase1_curriculum_q=torch.as_tensor(q_reset,dtype=u._anchor.dtype,device=u.device)
        self.reset_report={'q_start7':q_reset.tolist(),'source':'FIXED_DESIGN_HOME_NO_EPISODE_INPUT'}
        print('[FR3_LEGAL_FIXED_HOME] '+json.dumps(self.reset_report),flush=True)
        # Frozen scene mount: R_mount rotates mount-local -Z onto
        # nominal_down (expressed in link8).  The cylinder extends toward
        # mount-local -Z, so the link8 nominal tip is +L*nominal_down.
        # Prior Phase1A revision incorrectly used -L*nominal_down.  The
        # following independent mounted-geometry assertion is retained.
        self.nominal_tip_offset_link8_m=nominal_tool_tip_offset(nominal_down)
        phys_tip_from_fixed_mount=self.nominal_R@np.array([0.,0.,-.04])
        nominal_tip=np.asarray(self.nominal_tip_offset_link8_m,dtype=float)
        if not np.allclose(phys_tip_from_fixed_mount,
                           nominal_tip,atol=1e-10,rtol=0):
            raise RuntimeError('PHASE1_NOMINAL_TIP_SIGN_GEOMETRY_MISMATCH:'+
                json.dumps({'geometry_tip_link8_m':phys_tip_from_fixed_mount.tolist(),
                            'controller_tip_link8_m':nominal_tip.tolist(),
                            'nominal_down_link8':nominal_down.tolist()},sort_keys=True))
        print('[PHASE1A_NOMINAL_PEG_MOUNT_AUDIT] '+json.dumps({
            'mount_minus_Z_to_nominal_down':nominal_down.tolist(),
            'scene_peg_tip_from_mount_minus_Z_link8_m':phys_tip_from_fixed_mount.tolist(),
            'controller_nominal_tip_link8_m':nominal_tip.tolist(),
            'consistency':'PASS',
            'randomized_mount_not_used_for_actor_ik':True,
        },sort_keys=True),flush=True)
        # Static robot-design masses only.  Never query PhysX true gravity
        # forces, inertia tensors, randomized mounts or world object poses.
        self.nominal_mass_model=NominalGravityModel(self.model,
            read_static_usd_masses(constants['stage'],self.model))
        self.nominal_ff_last={'status':'NOT_APPLIED_YET',
            'static_mass_sha256':self.nominal_mass_model.data_hash}
        self.nominal_ff_max_abs_nm=0.
        print('[PHASE1A_STATIC_NOMINAL_MODEL] '+json.dumps({
            'mass_model_sha256':self.nominal_mass_model.data_hash,
            'link_count':len(self.nominal_mass_model.masses),
            'total_mass_kg':sum(m.mass_kg for m in self.nominal_mass_model.masses),
            'nominal_tip_offset_link8_m':self.nominal_tip_offset_link8_m,
            'source':'STATIC_FR3_USD_LINK_MASS_AND_COM_NOT_PHYSX_RUNTIME',
            'not_certified_against_physx':True,
        },ensure_ascii=False),flush=True)
        self.scene_seed=int(args.seed)
        self.final_observation_before_autoreset=None
        self.last_phase1_step=None
        self.index=-1;self.step=0;self.ready=False;self.last_raw=None
        self.last_policy_obs=None
        self.last_actor=None;self.last_reward={'reward':0.,'done':False,'success':False,'reason':'SETTLE'}
        self.last_decision=None;self.last_q_target=None;self.last_actor_action=None
        self.report=[];self._last_obs_step=0
        # Bounded legal RGB-D diagnostic samples; never consumed by Actor/IK.
        self._visual_evidence=[]
        self._global_blind_evidence=None
        self._visual_capture_count={'valid':0,'invalid':0}
    def reset(self):
        self.index+=1;self.step=0;self.ready=False;self._last_obs_step=0
        self._last_scored_step=None
        self.observer.reset();self.global_fallback.reset();self.reward.reset()
        q=self.u._anchor[0,self.u.arm_ids].detach().cpu().numpy().astype(float)
        self.latch.reset(q)
        self.last_reward={'reward':0.,'done':False,'success':False,'reason':'RESET_PENDING'}
        self.last_actor=None;self.last_policy_obs=None;self.last_raw=None
        # Pure evidence; scene labels do not choose home, guard, reward or terminal.
        self.report.append({'episode':self.index,'seed':self.scene_seed,
            'reset_status':'FIXED_HOME_SETTLE_PENDING','policy_rollout_started':False,
            'fixed_home_reset':self.reset_report,'same_collision_geometry_as_first_episode':self.index>0})
    def pre_physics(self,actions):
        if tuple(actions.shape)!=(1,5) or not torch.isfinite(actions).all():
            raise RuntimeError('FORMAL_ACTION_INVALID')
        self.step+=1
        raw=actions[0].detach().cpu().numpy().astype(float)
        self.last_actor_action=raw.tolist()
        if not self.ready:
            qtar,_=self.latch.accept(decision_status='RESET_PENDING')
            self.last_decision={'status':'RESET_PROOF_PENDING','motion_reason':'SETTLE','contact_descent_allowed':False}
        else:
            # Current encoder q is a FEEDBACK measurement, not the next
            # command's integration origin.  Using measured q as the IK origin
            # made each exploratory action chase gravity/tracking drift:
            # at step 23, J2 command had moved 0.349 rad from its safe anchor
            # although only 15 PPO actions at max 0.012 rad/joint were issued.
            measured_q=self.u.robot.data.joint_pos[0,self.u.arm_ids].detach().cpu().numpy().astype(float)
            reference_q=np.asarray(self.latch.target,dtype=float).copy()
            tracking_lag=float(np.max(np.abs(measured_q-reference_q)))
            obs=self.last_actor
            if obs is None:raise RuntimeError('POLICY_ACTOR_OBSERVATION_MISSING')
            # If the actuator cannot track its commanded target, pause policy
            # exploration and keep the last safe reference. Never chase drift.
            if not np.isfinite(tracking_lag) or tracking_lag > 0.08:
                qtar,_=self.latch.accept(decision_status='TRACKING_LAG_HOLD')
                self.last_decision={'status':'TRACKING_LAG_HOLD',
                    'motion_reason':'ACTUATOR_TRACKING_LAG',
                    'tracking_lag_rad':tracking_lag,
                    'contact_descent_allowed':False,
                    'max_abs_joint_step_rad':0.0}
            else:
                d=solve_action5_to_joints(raw,reference_q,self.model,self.action_cfg,self.ik_cfg,
                    tip_offset_link8_m=self.nominal_tip_offset_link8_m,
                    wrist_relative_valid=obs.wrist_relative_valid,
                    wrist_relative_age_s=float(self.last_raw['wrist'].get('relative_age_s',-1)) if obs.wrist_relative_valid else float('inf'),
                    wrist_estimated_radial_m=obs.wrist_radial_m,
                    wrist_estimated_tilt_rad=obs.wrist_tilt_rad)
                # Stage0's 0.25-rad NONCONTACT envelope is not a Phase1
                # limit. Keep 0.08-rad tracking HOLD, finite q/dq and joint
                # limits. All accepted commands still arise from PPO + legal IK.
                qtar,_=self.latch.accept(decision_status=d.status,q_target7=d.q_target)
                self.last_decision={'status':d.status,
                    'motion_reason':d.motion_reason,
                    'tracking_lag_rad':tracking_lag,
                    'contact_descent_allowed':d.contact_descent_allowed,
                    'max_abs_joint_step_rad':d.max_abs_joint_step_rad}
        self.last_q_target=qtar.tolist()
        u=self.u
        u._ref=u._anchor.clone()
        u._ref[0,u.arm_ids]=torch.as_tensor(qtar,dtype=u._ref.dtype,device=u.device)
        # Reuse the second-gen previously exercised PI+implicit-PD actuation.
        error=u._ref[:,u.arm_ids]-u.robot.data.joint_pos[:,u.arm_ids]
        step=torch.clamp(1.0*.05*error,-.004,.004)
        u._bias[:,u.arm_ids]=torch.clamp(u._bias[:,u.arm_ids]+step,-.12,.12)
        u._pd_target=u._ref.clone();u._pd_target[:,u.arm_ids]+=u._bias[:,u.arm_ids]
        # Nominal robot gravity feedforward, not simulator/oracle gravity.
        # The original scene's _apply_action performs position-target write,
        # then returns for formal-phase1a. Therefore this effort is authored
        # once per controller step here; no special-case hole command is used.
        nominal_tau=self.nominal_mass_model.effort_nm(
            u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy())
        effort_limits=u.robot.data.joint_effort_limits[0,u.arm_ids].detach().cpu().numpy()
        nominal_tau=validate_joint_ff(nominal_tau,effort_limits,max_fraction=.75)
        if np.linalg.norm(nominal_tau)<.01:
            raise RuntimeError('PHASE1A_NOMINAL_G_TORQUES_UNEXPECTEDLY_ZERO')
        command=torch.zeros((1,int(u.robot.num_joints)),dtype=u._pd_target.dtype,device=u.device)
        command[:,u.arm_ids]=torch.as_tensor(nominal_tau,dtype=command.dtype,device=u.device)
        u.robot.set_joint_effort_target(command)
        buffer=u.robot.data.joint_effort_target[0,u.arm_ids].detach().cpu().numpy()
        if not np.allclose(buffer,nominal_tau,rtol=0,atol=1e-3):
            raise RuntimeError('PHASE1A_NOMINAL_G_EFFORT_BUFFER_MISMATCH')
        self.nominal_ff_max_abs_nm=max(self.nominal_ff_max_abs_nm,
                                      float(np.max(np.abs(nominal_tau))))
        self.nominal_ff_last={'status':'APPLIED_TO_EFFORT_TARGET',
            'source':'STATIC_NOMINAL_LINK_MASSES_AND_MEASURED_Q_ONLY',
            'static_mass_sha256':self.nominal_mass_model.data_hash,
            'command_arm7_nm':nominal_tau.tolist(),
            'max_abs_command_nm':float(np.max(np.abs(nominal_tau))),
            'note':'effort-buffer readback is not proof of physical hold'}
    def observe(self):
        if self.step==0 or self._last_obs_step==self.step:
            return (torch.zeros((1,OBS_DIM),dtype=torch.float32,device=self.u.device)
                    if self.last_policy_obs is None else
                    torch.as_tensor(self.last_policy_obs,device=self.u.device).reshape(1,OBS_DIM))
        self._last_obs_step=self.step
        u=self.u
        qdq=torch.cat((u.robot.data.joint_pos[:,u.arm_ids],u.robot.data.joint_vel[:,u.arm_ids]),dim=-1)[0].detach().cpu().numpy()
        data={}
        for name in ('top','oblique','wrist'):
            camera=u.rgbd_cameras[name]
            rgb=camera.data.output['rgb'][0].detach().cpu().numpy().copy()
            depth=camera.data.output['distance_to_image_plane'][0].detach().cpu().numpy().copy()
            k=camera.data.intrinsic_matrices[0].detach().cpu().numpy().copy()
            data[name]=(rgb,depth,k,int(camera.frame[0].item()))
        o,w=data['oblique'],data['wrist']
        raw=self.observer.observe(step=self.step,qdq14=qdq,
            oblique_rgb=o[0],oblique_depth_m=o[1],oblique_K=o[2],oblique_healthy=True,oblique_frame=o[3],
            wrist_rgb=w[0],wrist_depth_m=w[1],wrist_K=w[2],wrist_healthy=True,wrist_frame=w[3])
        raw,self.last_global_diagnostic=self.global_fallback.fuse(
            raw, rgb=data['top'][0], depth_m=data['top'][1],
            K=data['top'][2], frame=data['top'][3])
        self.last_raw=raw
        # Save real RGB-D at the last blind step (including during settle).
        # This is passive failure evidence and does not enter PPO.
        if not raw['oblique']['valid'] and not raw['wrist']['relative_valid']:
            self._global_blind_evidence=(
                {n:(data[n][0].copy(),data[n][1].copy(),data[n][2].copy())
                 for n in ('top','oblique')},
                {'step':int(self.step),'oblique_reason':raw['oblique'].get('reason'),
                 'top_reason':self.last_global_diagnostic.get('reason')})
        # Diagnostic-only legal RGB-D, intrinsics, frame counters and encoders.
        # The private geometry remains in the scorer and is not accessed here.
        if raw['wrist_scheduled']:
            wf=raw['wrist']
            sample={'episode':int(self.index),'step':int(self.step),
                'wrist_frame':int(w[3]),'oblique_frame':int(o[3]),
                'scheduled':True,'fresh':bool(wf['fresh']),
                'peg_valid':bool(wf['peg_valid']),
                'hole_valid':bool(wf['hole_valid']),
                'relative_valid':bool(wf['relative_valid']),
                'source':wf.get('source'),'joint_method':wf.get('joint_method'),
                'joint_reason':wf.get('joint_reason'),
                'peg_reason':wf.get('peg_reason'),
                'v03_hole_reason':wf.get('v03_hole_reason'),
                'v03_relative_reason':wf.get('v03_relative_reason'),
                'v03_input_reason':wf.get('v03_input_reason'),
                'hole_prior_reason':wf.get('hole_prior_reason'),
                'peg_top_cropped':bool(wf.get('peg_top_cropped',False)),
                'hole_bottom_cropped':bool(wf.get('hole_bottom_cropped',False)),
                'legal_q7':qdq[:7].tolist(),
                'legal_dq7':qdq[7:].tolist()}
            # Observe is sometimes invoked from the terminal scorer before
            # the next episode's automatic reset. Preserve exact step matching.
            if (isinstance(self.last_phase1_step,dict)
                    and self.last_phase1_step.get('step')==self.step):
                self.last_phase1_step['legal_wrist_diagnostics']=sample
            # Keep at most 4 rejected and 3 accepted pairs in RAM.
            # Save only in entrypoint.finally; no I/O in the control loop.
            cls='valid' if wf['relative_valid'] else 'invalid'
            lim=3 if cls=='valid' else 4
            if self.ready and self._visual_capture_count[cls]<lim:
                self._visual_capture_count[cls]+=1
                self._visual_evidence.append((sample,
                    w[0].copy(),w[1].copy(),w[2].copy()))
        self.last_actor=self.actor_builder.build(raw)  # unchanged 42D semantic contract
        self.last_policy_obs=pack_obs(self.last_actor.values,
            data['top'][0],data['top'][1],data['oblique'][0],data['oblique'][1])
        return torch.as_tensor(self.last_policy_obs,dtype=torch.float32,device=u.device).reshape(1,OBS_DIM)
    def legal_encoder_safety(self):
        u=self.u
        q=u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
        dq=u.robot.data.joint_vel[0,u.arm_ids].detach().cpu().numpy().astype(float)
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise RuntimeError('LEGAL_ENCODER_NONFINITE')
        lo,hi=self.model.soft_limits7().T
        reasons=[]
        if np.max(np.abs(dq))>1.5: reasons.append('JOINT_SPEED_GT_1P5_RAD_S')
        if np.any(q<lo-.005) or np.any(q>hi+.005): reasons.append('ENCODER_SOFT_JOINT_LIMIT')
        tracking=float(np.max(np.abs(q-np.asarray(self.latch.target))))
        if tracking>.12: reasons.append('JOINT_TRACKING_GT_0P12_RAD')
        return q,dq,reasons,tracking

    def private_reward_after_step(self):
        # Legacy generated scene callback name retained; the reward is LEGAL ONLY.
        # Score post-physics RGB-D and encoders exactly once. Only after reward
        # and termination have been fixed, collect optional private evidence.
        if self._last_scored_step==self.step: return
        self._last_scored_step=self.step
        q,dq,reasons,tracking=self.legal_encoder_safety()
        if not self.ready:
            if reasons: raise RuntimeError('LEGAL_HOME_SETTLE_UNSAFE:'+','.join(reasons))
            self.last_reward={'reward':0.,'done':False,'terminated':False,'truncated':False,'success':False,'reason':'SETTLE'}
            return
        x=self.observe()
        p,R=self.model.fk_link8_B(q)
        axis=R@np.array([0.,0.,1.])
        nominal_tip=p+R@np.asarray(self.nominal_tip_offset_link8_m,dtype=float)
        result=self.reward.step(x[0].detach().cpu().numpy(),nominal_tip_B_m=nominal_tip,
            nominal_axis_B=axis,raw_action5=self.last_actor_action,
            motion_status=self.last_decision['status'],unsafe=bool(reasons))
        done=bool(result.done)
        self.last_reward={'reward':result.reward,'done':done,'terminated':done,'truncated':False,
            'success':False,'training_proxy_success':result.candidate,'reason':result.reason,'terms':result.terms}
        # These are only legal measurements and training signals; no physical
        # success claims from nominal FK or visual candidates.
        self.last_phase1_step={'step':self.step,'policy_step':self.reward.steps,
            'q7':q.tolist(),'dq7':dq.tolist(),'q_target7':self.last_q_target,
            'tracking_lag_rad':tracking,'joint_speed_max_rad_s':float(np.max(np.abs(dq))),
            'safety':reasons,'actor_action5':self.last_actor_action,'ik_decision':self.last_decision,
            'legal_wrist_relative_valid':bool(self.last_actor.wrist_relative_valid),
            'legal_wrist_fresh':bool(self.last_actor.wrist_relative_fresh),
            'legal_global_sensor':dict(self.last_global_diagnostic),
            'active_partial_cues12':self.last_policy_obs[42:].tolist(),
            'legal_radial_m':result.radial_m,'legal_tilt_rad':result.tilt_rad,
            'reward_terms':result.terms,'reward':result.reward,'terminated':done,'truncated':False,
            'reason':result.reason,'success_claim':False,
            'train_proxy':{'depth_m':result.estimated_depth_m,'depth_reward':result.terms['visual_insertion'],
                           'hold_steps':result.hold_steps,'success_candidate':result.candidate,
                           'unsafe':result.unsafe,'source':'LEGAL_CURRENT_RGBD_ONLY'}}
        if done:
            self.final_observation_before_autoreset=x.detach().clone()
        # Passive independent evaluator. The result is not consulted again by
        # this function or by any learner/control logic.
        evidence=collect_private_evidence(self.u,self.end_id)
        for key in ('geometry_private','tip_world_private_m','hole_world_private_m',
                    'contact_physx_sensor','evaluation_error','contact_evaluation_error'):
            if key in evidence:self.last_phase1_step[key]=evidence[key]
        if done:
            self.report[-1]['final_private_step']=self.last_phase1_step
            self.report[-1]['episode_reason']=result.reason

    def audit_reset(self):
        # Legal readiness: encoder hold and an actual sampled observation.
        # No test against the true opening or actual installed peg pose.
        if self.ready or self.last_actor is None or self.last_raw is None:
            raise RuntimeError('LEGAL_HOME_OBSERVATION_NOT_READY')
        q,dq,reasons,tracking=self.legal_encoder_safety()
        if reasons or tracking>.008 or np.max(np.abs(dq))>.04:
            raise RuntimeError('LEGAL_HOME_NOT_STABLE')
        audit={'status':'FIXED_HOME_ENCODER_HOLD_PASS','fixed_q7':list(FIXED_HOME_Q7),
               'tracking_rad':tracking,'max_dq_rad_s':float(np.max(np.abs(dq))),
               'oblique_valid':bool(self.last_actor.oblique_valid),
               'global_sensor_source':str(self.last_global_diagnostic.get('source')),
               'global_sensor_reason':str(self.last_global_diagnostic.get('reason')),
               'oblique_original_reason':self.last_raw['oblique'].get('reason'),
               'wrist_relative_valid':bool(self.last_actor.wrist_relative_valid),
               'private_geometry_not_used':True}
        self.ready=True
        # Report actual scene geometry as evidence only, after readiness fixed.
        # A malformed sidecar cannot alter readiness or the learning reward.
        rec=self.report[-1]
        rec['reset_status']=audit['status'];rec['policy_rollout_started']=True
        rec['legal_reset_audit']=audit
        try:
            private=self.u.episode_truth
            rec['private_reset_params_for_audit_only']={'hole_w':list(private['hole_center_world_m']),
                'mount_xy_link8':list(private['mount_xy_in_link8_m']),
                'mount_tilt_deg':list(private['mount_roll_pitch_deg'])}
        except Exception as exc: rec['scene_evidence_error']=repr(exc)
        return audit
