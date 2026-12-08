"""Strict sensor-only PPO runtime. Private scene evidence is write-only logging."""
from __future__ import annotations

# Isolated training curriculum only; never imported by base V2.2.
_FR3_TRAIN_SHALLOW_NO_WRIST_TERMINAL = True
import json, math, time, os
import numpy as np
import torch
from pathlib import Path
from dataclasses import replace
from nominal_fr3_kinematics import NominalFR3Model,quat_rot
from nominal_ik_bridge import solve_action5_to_joints,IKConfig
from action_contract import ActionConfig
from legal_training_reward import LegalReward, FIXED_HOME_Q7, HORIZON
from evaluation_sidecar import collect_private_evidence
from legal_global_fusion import FixedTopFallback
from fresh_observation import OBS_DIM, encode as encode_fresh
from geometry_obs import pack as pack_geometry
from relative_obs import encode as encode_relative
from robust_geometry import RobustGeometryMemory
from private_geometry_feedback import geometry as private_geometry, candidate as physical_candidate, HOLD_STEPS
# A54D experiment overlay, never installed into frozen V2.2 sources.
from partial_wrist_bridge import PartialWristBridge
from reward_sensor_proof import FrameAttestor
from contact_entry_contract import contact_gate, postphysics_contact_abort
from fresh_reward import FreshShaper
print('[FR3_NEARHOLE_GEOMETRY_RUNTIME_LOADED] '+__file__, flush=True)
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

def approach_ablation(obs30, fresh, variant):
    """Legal input-only, eval-only candidate; no private geometry or direction commands."""
    x=np.asarray(obs30,dtype=np.float32).copy()
    if x.shape!=(30,) or not np.isfinite(x).all() or variant not in ('E',):
        raise RuntimeError('ABLATION_BAD_INPUT')
    radius_mm=float(np.linalg.norm(x[14:16]))*100.0
    eligible=bool(fresh and x[17]>.5 and x[23]<=.5 and x[28]<=.5)
    t=float(np.clip((radius_mm-10.0)/20.0,0.,1.)) if eligible else 0.
    w=t*t*(3.-2.*t)
    gain=1.+3.*w
    # Only XY scale eligibility expands. Input gain is exactly D.
    scale_eligible=bool(fresh and x[17]>.5)
    st=float(np.clip((radius_mm-10.0)/10.0,0.,1.)) if scale_eligible else 0.
    sw=st*st*(3.-2.*st)
    far_t=float(np.clip((radius_mm-30.0)/40.0,0.,1.)) if scale_eligible else 0.
    far_w=far_t*far_t*(3.-2.*far_t)
    scale_mm=.09+.09*sw+.36*far_w
    if w>0:
        x[14:16]=np.clip(x[14:16]*gain,-2.,2.)
    return x, dict(variant=variant,coarse_fresh=bool(fresh),eligible=eligible,
                   coarse_radius_mm=radius_mm,weight=w,input_gain=gain,xy_scale_mm=scale_mm,
                   scale_eligible=scale_eligible,scale_weight=sw,far_scale_weight=far_w)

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
        # Legal depth-only *partial* geometry. No private truth or rewards enter.
        self.a54d_partial_bridge=PartialWristBridge()
        self.a54d_last_diag={'status':'NOT_OBSERVED','peg_feature':False,
                             'hole_feature':False,'latency_ms':0.0}
        # link0/world mounting: scene robot root declared at (0,0,0), identity.
        # No body pose from PhysX or hidden camera metadata enters calibration.
        from nominal_wrist_axis_prior import StaticWristMount
        self.static_mount=StaticWristMount()
        # The configured camera mounting translation is a STATIC calibration.
        mount=u.wrist_camera_mount
        if mount.get('preset')!='compact_up20' or not np.allclose(mount['local_pos_m'],[.09,0.,.005],atol=1e-7,rtol=0):
            raise RuntimeError('GEOMETRY_MEMORY_STATIC_MOUNT_MISMATCH')
        if not np.allclose(mount['local_rot_wxyz'],[.3664346579162378,-.6047525456563286,.6047525456563286,-.3664346579162377],atol=1e-7,rtol=0):
            raise RuntimeError('GEOMETRY_MEMORY_STATIC_ROTATION_MISMATCH')
        self.geometry_memory=RobustGeometryMemory(self.static_mount.R_link8_cv,mount['local_pos_m'])
        self.last_memory={'valid':False,'status':'NOT_OBSERVED'}
        c=StaticCalibration(tuple(map(tuple,np.eye(3))), (0.,0.,0.),
                            tuple(map(tuple,self.static_mount.R_link8_cv)))
        self.actor_builder=LegalActorBuilder(c,self.model)
        self.global_fallback=FixedTopFallback(
            constants['top_eye'], constants['top_target'], float(geom.HOLE_BASE_WORLD[2]))
        self.last_global_diagnostic={'source':'NOT_OBSERVED'}
        self.latch=AcceptedTargetLatch()
        self.reward=LegalReward()
        self.shallow_shaper=FreshShaper()
        self.reward_frame_attestor=FrameAttestor()
        self.last_reward_sensor_proof=None
        self.contact_sensor_last=None
        self._last_contact_nominal_tip_z=None
        # Fixed task workspace, anchored in ROBOT BASE / known robot design, never
        # in per-episode hidden hole pose. Limit is generous enough for ±50mm XY.
        self.action_cfg=ActionConfig(max_xy_step_m=.0006,max_z_step_m=.0004,
            max_tilt_step_rad=.0015,
            workspace_lower_B_m=(.25,-.16,.414),workspace_upper_B_m=(.78,.16,.88),
            # CANDIDATE deep-training travel floor: Z is the STATIC scene
            # design plane, never randomized hole XY or true peg pose.
            # Retain the existing 22mm legal encoder maximum; physical preflight required.
            no_wrist_safe_nominal_tip_z_B_m=float(geom.HOLE_BASE_WORLD[2]-.022))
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
        self.curriculum_episode_next=0
        self.curriculum_reset_meta=[]
        q_reset,reset_meta=self.make_curriculum_q(0)
        self.curriculum_reset_meta.append(reset_meta)
        if np.any(q_reset < soft[:,0]+.035) or np.any(q_reset > soft[:,1]-.035):
            raise RuntimeError('LEGAL_FIXED_HOME_OUTSIDE_JOINT_LIMITS')
        u._phase1_curriculum_q=torch.as_tensor(q_reset,dtype=u._anchor.dtype,device=u.device)
        self.reset_report={'q_start7':q_reset.tolist(),'source':reset_meta.get('source','TRAIN_RESET_PRIVILEGED_COURSE_ONLY'),'course':reset_meta}
        print('[FR3_NEARHOLE_COURSE_RESET_PREPARED] '+json.dumps(self.reset_report),flush=True)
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
    def make_curriculum_q(self,episode_idx):
        if os.environ.get('FR3_COURSE') != 'fixed_home':
            raise RuntimeError('FIXED_HOME_REQUIRED')
        if os.environ.get('FR3_MODE') not in ('collect','eval'):
            raise RuntimeError('FIXED_HOME_STAGE2_MODE_INVALID')
        q=np.asarray(FIXED_HOME_Q7,dtype=float).copy()
        return q, {'level':0,'episode_index':int(episode_idx),'reset_q7':q.tolist(),
                   'source':'STATIC_FIXED_HOME_Q7','truth_used_by_reset':False,'start_not_policy_success':True}

    def reset(self):
        self.index+=1;self.step=0;self.ready=False;self._last_obs_step=0
        self._last_scored_step=None
        self.observer.reset();self.global_fallback.reset();self.reward.reset()
        self.shallow_shaper.reset()
        self.geometry_memory.reset()
        self.last_memory={"valid":False,"status":"RESET"}
        self.new_geometry_frame=None; self.new_geometry={"valid":False}; self.private_hold=0; self.prev_private_tilt=None
        self.a54d_partial_bridge.reset()
        self.a54d_last_diag={'status':'RESET','peg_feature':False,
                             'hole_feature':False,'latency_ms':0.0}
        self.reward_frame_attestor.reset()
        self.last_reward_sensor_proof=None
        self.contact_sensor_last=None
        self._last_contact_nominal_tip_z=None
        q=self.u._anchor[0,self.u.arm_ids].detach().cpu().numpy().astype(float)
        self.latch.reset(q)
        self.last_reward={'reward':0.,'done':False,'success':False,'reason':'RESET_PENDING'}
        self.last_actor=None;self.last_policy_obs=None;self.last_raw=None
        # Pure evidence; scene labels do not choose home, guard, reward or terminal.
        self.report.append({'episode':self.index,'seed':self.scene_seed,
            'reset_status':'COURSE_SETTLE_PENDING','policy_rollout_started':False,
            'course_reset':self.curriculum_reset_meta[min(self.index,len(self.curriculum_reset_meta)-1)],'same_collision_geometry_as_first_episode':self.index>0})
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
                # Strictly legal, fail-closed pre-contact permit. The prior 15mm
                # line stays in action_contract; crossing it now requires a
                # fresh Wrist RGB-D relative estimate with conservative margin.
                # Privileged hole/mount truth is NEVER read in this call.
                age=float(self.last_raw['wrist'].get('relative_age_s',-1)) if obs.wrist_relative_valid else float('inf')
                permit,gate_reason=contact_gate(
                    valid=bool(obs.wrist_relative_valid),fresh=bool(obs.wrist_relative_fresh),
                    age_s=age,radial_m=float(obs.wrist_radial_m),
                    tilt_rad=float(obs.wrist_tilt_rad))
                # Constant action bounds per experiment, never selected from private geometry.
                # Retention uses the original Stage1 control contract exactly.
                retention=os.environ.get('FR3_COURSE')=='retention'
                config=replace(self.action_cfg,max_xy_step_m=.000036 if retention else .000090,
                               max_z_step_m=.00024 if retention else .00012,
                               max_tilt_step_rad=.000070 if retention else .000175)
                # Candidate scale is set for this exact Actor input, before env.step.
                spec=getattr(self,'eval_approach_spec',None)
                if os.environ.get('FR3_MODE')!='eval' or spec is None or spec['variant'] not in ('E',) or retention:
                    raise RuntimeError('ABLATION_EVAL_CONTRACT')
                scale=float(spec['xy_scale_mm'])*.001
                if not .00009-1e-12<=scale<=.00054+1e-12:raise RuntimeError('ABLATION_SCALE_BOUNDS')
                config=replace(config,max_xy_step_m=scale)
                d=solve_action5_to_joints(raw,reference_q,self.model,config,self.ik_cfg,
                    tip_offset_link8_m=self.nominal_tip_offset_link8_m,
                    wrist_relative_valid=permit,
                    wrist_relative_age_s=age if permit else float('inf'),
                    wrist_estimated_radial_m=obs.wrist_radial_m,
                    wrist_estimated_tilt_rad=obs.wrist_tilt_rad)
                # Stage0's 0.25-rad NONCONTACT envelope is not a Phase1
                # limit. Keep 0.08-rad tracking HOLD, finite q/dq and joint
                # limits. All accepted commands still arise from PPO + legal IK.
                qtar,_=self.latch.accept(decision_status=d.status,q_target7=d.q_target)
                self.last_decision={'status':d.status,
                    'motion_reason':d.motion_reason,
                    'tracking_lag_rad':tracking_lag,
                    'contact_gate_reason':gate_reason,
                    'contact_descent_allowed':d.contact_descent_allowed,
                    'max_abs_joint_step_rad':d.max_abs_joint_step_rad,
                    'ablation_xy_scale_mm':float(config.max_xy_step_m*1000)}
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
        # Additional PILOT-only abort from legal encoder FK; no true peg or
        # randomized hole pose. Protects against untracked physical drift.
        nominal_link8_B,nominal_link8_R=self.model.fk_link8_B(q)
        measured_nominal_tip_B=nominal_link8_B + nominal_link8_R @ np.asarray(
            self.nominal_tip_offset_link8_m,dtype=float)
        # This is an absolute conservative maximum INSERTION depth 22mm
        # measured with encoder+nominal FK and the fixed design plane ONLY.
        # It is NOT the random physical peg-tip truth; extra margin is needed.
        if measured_nominal_tip_B[2]<float(self.geom.HOLE_BASE_WORLD[2])-.022:
            reasons.append('CONTACT_PILOT_NOMINAL_DEPTH_GT_22MM_ABORT')
        return q,dq,reasons,tracking


