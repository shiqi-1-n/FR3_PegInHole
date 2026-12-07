"""FR3 runtime: final E inference implementation."""
from __future__ import annotations

# Phase1A Runtime
# Isolated training curriculum only; never imported by base V2.2.
_FR3_TRAIN_SHALLOW_NO_WRIST_TERMINAL = True
import json, math, time, os
import numpy as np
import torch
from pathlib import Path
from dataclasses import replace
from fr3_insert.kinematics import NominalFR3Model
from fr3_insert.kinematics import quat_rot
from fr3_insert.kinematics import solve_action5_to_joints
from fr3_insert.kinematics import IKConfig
from fr3_insert.control import ActionConfig
from fr3_insert.metrics import LegalReward
from fr3_insert.metrics import FIXED_HOME_Q7
from fr3_insert.metrics import HORIZON
from fr3_insert.metrics import collect_private_evidence
from fr3_insert.observation import OBS_DIM
from fr3_insert.observation import encode_actor30 as encode_fresh
from fr3_insert.observation import pack_geometry54 as pack_geometry
from fr3_insert.memory import RobustGeometryMemory
from fr3_insert.metrics import geometry as private_geometry
from fr3_insert.metrics import candidate as physical_candidate
from fr3_insert.metrics import HOLD_STEPS
# A54D experiment overlay, never installed into frozen V2.2 sources.
from fr3_insert.perception import PartialWristBridge
from fr3_insert.metrics import FrameAttestor
from fr3_insert.control import contact_gate
from fr3_insert.control import postphysics_contact_abort
from fr3_insert.metrics import FreshShaper
print('[FR3_NEARHOLE_GEOMETRY_RUNTIME_LOADED] '+__file__, flush=True)
from fr3_insert.observation import StaticCalibration
from fr3_insert.observation import LegalActorBuilder
from fr3_insert.observation import AcceptedTargetLatch
from fr3_insert.observation import RGBDObserver
from fr3_insert.kinematics import NominalGravityModel
from fr3_insert.kinematics import read_static_usd_masses
from fr3_insert.kinematics import nominal_tool_tip_offset
from fr3_insert.kinematics import validate_joint_ff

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
    st=float(np.clip((radius_mm-10.0)/20.0,0.,1.)) if scale_eligible else 0.
    sw=st*st*(3.-2.*st)
    scale_mm=.09+.09*sw
    if w>0:
        x[14:16]=np.clip(x[14:16]*gain,-2.,2.)
    return x, dict(variant=variant,coarse_fresh=bool(fresh),eligible=eligible,
                   coarse_radius_mm=radius_mm,weight=w,input_gain=gain,xy_scale_mm=scale_mm,
                   scale_eligible=scale_eligible,scale_weight=sw)

class InsertionRuntime:
    def __init__(self,u, geom, constants, args):
        import hashlib
        from pxr import Gf
        self.u=u;self.geom=geom;self.constants=constants;self.args=args
        base_ids,_=u.robot.find_bodies('fr3_link0')
        if len(base_ids)!=1 or len(u.link8_ids)!=1:
            raise RuntimeError('FORMAL_LINK0_LINK8_PHYSICS_IDS_INVALID')
        self.base_id=int(base_ids[0])
        self.end_id=int(u.link8_ids[0])
        source=Path('/fr3/single_hole/assets/verified_nominal_chain.json')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=CHAIN_HASH:
            raise RuntimeError('FROZEN_FR3_CHAIN_SHA_MISMATCH')
        names=[u.robot.joint_names[int(i)] for i in u.arm_ids]
        if names != [f'fr3_joint{i}' for i in range(1,8)]:raise RuntimeError('FORMAL_JOINT_ORDER_MISMATCH')
        soft=u.robot.data.soft_joint_pos_limits[0,u.arm_ids].detach().cpu().numpy()
        self.model=NominalFR3Model(json.loads(source.read_text()),soft)
        self.observer=RGBDObserver(oblique_eye_world_m=constants['ob_eye'],
            oblique_look_at_world_m=constants['ob_target'],oblique_plane_z_m=float(geom.HOLE_BASE_WORLD[2]),
            wrist_period_steps=1)
        # Legal depth-only *partial* geometry. No private truth or rewards enter.
        self.a54d_partial_bridge=PartialWristBridge()
        self.a54d_last_diag={'status':'NOT_OBSERVED','peg_feature':False,
                             'hole_feature':False,'latency_ms':0.0}
        # link0/world mounting: scene robot root declared at (0,0,0), identity.
        # No body pose from PhysX or hidden camera metadata enters calibration.
        from fr3_insert.memory import StaticWristMount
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
        q_reset,reset_meta=self.fixed_home_target(0)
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
    def fixed_home_target(self,episode_idx):
        """Fixed encoder HOME; no sampled hole or mounting pose may influence reset."""
        if os.environ.get('FR3_COURSE')!='fixed_home' or os.environ.get('FR3_MODE')!='eval':
            raise RuntimeError('FIXED_HOME_EVAL_ONLY')
        q=np.asarray(FIXED_HOME_Q7,dtype=float).copy()
        return q, {'level':0,'episode_index':int(episode_idx),'reset_q7':q.tolist(),
                   'source':'STATIC_FIXED_HOME_Q7','truth_used_by_reset':False,'start_not_policy_success':True}

    def reset(self):
        self.index+=1;self.step=0;self.ready=False;self._last_obs_step=0
        self._last_scored_step=None
        self.observer.reset();self.reward.reset()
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
                if not .00009-1e-12<=scale<=.00018+1e-12:raise RuntimeError('ABLATION_SCALE_BOUNDS')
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
        # Diagnostic candidate: no return to unvalidated RGB aperture on failure.
        self.last_global_diagnostic={'source':'oblique' if raw['oblique']['valid'] else 'none',
            'top_frame':int(data['top'][3]), 'top_valid':False,
            'reason':None if raw['oblique']['valid'] else raw['oblique'].get('reason'),
            'top_fallback_disabled_for_depth_validation':True}
        # A54D: keep original precision-relative flags unchanged. Only add
        # separate peg/hole *partial* features after fresh-camera checks.
        started=time.perf_counter()
        raw, partial_diag=self.a54d_partial_bridge.enrich(
            raw, wrist_depth_m=w[1], wrist_K=w[2], wrist_frame=w[3],
            sensor_healthy=True)
        self.a54d_last_diag={
            'status':partial_diag['status'],
            'new_partial_peg':bool(partial_diag['new_partial_peg']),
            'new_partial_hole':bool(partial_diag['new_partial_hole']),
            'precision_promoted':bool(partial_diag['precision_promoted']),
            'peg_feature':bool(raw['wrist']['peg_valid']),
            'hole_feature':bool(raw['wrist']['hole_valid']),
            'relative_valid':bool(raw['wrist']['relative_valid']),
            'latency_ms':round((time.perf_counter()-started)*1000,3),
            'wrist_frame':int(w[3]),
        }
        if self.a54d_last_diag['precision_promoted']:
            raise RuntimeError('A54D_PARTIAL_PRECISE_PROMOTION_FORBIDDEN')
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
        # 保留方案 A 54D 输入不变；证明供奖励使用的 RGB-D 帧确实更新。
        # 证明只含相机帧号、检测有效性与合法 Actor 掩码，绝无私有真值。
        self.last_reward_sensor_proof=self.reward_frame_attestor.observe(
            step=int(self.step), raw=raw, diagnostic=self.last_global_diagnostic,
            frames={name:int(data[name][3]) for name in ('top','oblique','wrist')},
            actor42=self.last_actor.values)
        p,R=self.model.fk_link8_B(qdq[:7])
        absolute54,self.new_geometry,self.new_geometry_frame=pack_geometry(self.last_actor.values,w,o,R@np.asarray(self.static_mount.R_link8_cv),self.new_geometry_frame)
        # Coarse center is the existing legal actor-builder output in robot base.
        # x[32] is valid, x[40] is fresh; never use private geometry here.
        coarse_B=absolute54[14:17].astype(float)*.1 if absolute54[32]>.5 and absolute54[40]>.5 else None
        self.new_geometry,self.last_memory=self.geometry_memory.observe_checked(self.new_geometry,int(w[3]),p,R,coarse_B)
        self.last_absolute_obs54=absolute54
        self.last_nominal_tip_B=p+R@np.asarray(self.nominal_tip_offset_link8_m,dtype=float)
        self.last_policy_obs=encode_fresh(absolute54,self.last_nominal_tip_B,self.new_geometry,self.last_memory)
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

    def private_reward_after_step(self):
        # Legacy generated scene callback name retained. In this ISOLATED
        # training pilot only, private post-physics geometry is converted to
        # SCALAR reward/MDP terminal. No policy/critic/control path receives it.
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
        # Contact force is used ONLY by training-environment failure terminal,
        # not passed to Actor/Critic, policy observations, IK or waypoint logic.
        # Sensor comes from actual link8 PhysX contact, not a truth-ray query.
        # If its shape, values or update fails, abort rather than invent zero.
        contact=self.u.sample_peg_contact_forces()
        if not isinstance(contact,dict) or not contact.get('sample_is_valid',False):
            raise RuntimeError('CONTACT_PILOT_FORCE_SENSOR_INVALID_FAIL_CLOSED')
        self.contact_sensor_last=dict(contact)
        force_reason=postphysics_contact_abort(contact)
        if force_reason:reasons.append(force_reason)
        plane=float(self.geom.HOLE_BASE_WORLD[2])
        nominal_tip_down_speed_m_s=0.0
        if self._last_contact_nominal_tip_z is not None:
            # Fixed 50ms controller step of pinned scene; q-derived nominal FK.
            nominal_tip_down_speed_m_s=max(0.0,(self._last_contact_nominal_tip_z-nominal_tip[2])/.05)
        self._last_contact_nominal_tip_z=float(nominal_tip[2])
        if nominal_tip[2]<plane+.020 and nominal_tip_down_speed_m_s>.008:
            reasons.append('CONTACT_PILOT_Z_SPEED_GT_8MM_S_ABORT')
        if nominal_tip[2]<plane+.001 and not _FR3_TRAIN_SHALLOW_NO_WRIST_TERMINAL:
            age=float(self.last_raw['wrist'].get('relative_age_s',-1)) if self.last_actor.wrist_relative_valid else float('inf')
            permit,why=contact_gate(valid=bool(self.last_actor.wrist_relative_valid),
                fresh=bool(self.last_actor.wrist_relative_fresh),age_s=age,
                radial_m=float(self.last_actor.wrist_radial_m),
                tilt_rad=float(self.last_actor.wrist_tilt_rad))
            if not permit:reasons.append('CONTACT_PILOT_WRIST_LOST_BELOW_FLOOR_'+why)
        if (not isinstance(self.last_reward_sensor_proof,dict) or
                self.last_reward_sensor_proof.get('step')!=self.step):
            raise RuntimeError('JOINT_APPROACH_SENSOR_PROOF_OUT_OF_SYNC')
        # TRAINING ENVIRONMENT ONLY: measure after PhysX action has executed.
        # These private geometry fields are never appended to actor observations,
        # critic inputs, action targets, nominal IK, or online guards.
        # Only scalar reward and task-MDP terminal receive derived feedback.
        evidence=collect_private_evidence(self.u,self.end_id)
        private_geom=evidence.get('geometry_private') or {}
        if private_geom.get('depth_m') is None or private_geom.get('radial_m') is None:
            raise RuntimeError('SHALLOW_TRAINING_PRIVATE_REWARD_GEOMETRY_MISSING')
        # Same passive reference construction as completed directional probe.
        private_axis=quat_rot(self.u.robot.data.body_quat_w[0,self.end_id].detach().cpu().numpy())@np.asarray(self.u.axis_link_local,float)
        g=private_geometry(evidence['tip_world_private_m'],private_axis,evidence['hole_world_private_m'])
        private_depth=g['depth_m']; private_radial=g['entry_radial_m']
        if not (np.isfinite(private_depth) and np.isfinite(private_radial)):
            raise RuntimeError('SHALLOW_TRAINING_REWARD_NONFINITE')
        result=self.reward.step(self.last_absolute_obs54.copy(),nominal_tip_B_m=nominal_tip,
            nominal_axis_B=axis,raw_action5=self.last_actor_action,
            motion_status=self.last_decision['status'],unsafe=bool(reasons),
            sensor_proof=self.last_reward_sensor_proof)
        # Scalar training feedback is deliberately isolated in a pure, tested
        # helper. Only its scalar output enters PPO's reward and MDP terminal.
        shallow=self.shallow_shaper.step(private_depth,private_radial,
            unsafe=bool(reasons),force=contact,tilt_rad=g['tilt_rad'],clearance_m=g['clearance_m'])
        reward_depth=shallow.depth_delta_reward
        reward_radial=shallow.radial_delta_reward
        milestone=shallow.milestone_reached
        # Keep step/action/HOLD costs and original coupled scalar shaping. Do not
        # double count the legacy visual proxy or reward a nominal pose as success.
        terms={k:result.terms[k] for k in ('step_cost','action_cost','action_change','safety_hold')}
        # Occlusion is expected during insertion. No reward for visibility itself.
        terms['step_cost']=-.0005
        terms['sensor_loss']=0.
        terms['train_private_depth_delta']=reward_depth
        terms['train_private_misaligned_descent_cost']=shallow.misaligned_descent_cost
        terms['train_private_radial_delta']=reward_radial
        terms['train_private_alignment_occupancy']=shallow.radial_occupancy_reward
        terms['train_private_tilt_delta']=0.
        self.prev_private_tilt=g['tilt_rad']
        self.private_hold=self.private_hold+1 if physical_candidate(g,bool(reasons),float(np.max(np.abs(dq)))) else 0
        success_candidate=self.private_hold>=HOLD_STEPS
        timeout=self.reward.steps>=HORIZON
        done=bool(reasons or success_candidate or timeout)
        reason='ENCODER_OR_CONTACT_SAFETY_STOP' if reasons else 'GEOMETRY_FORCE_HOLD_CANDIDATE' if success_candidate else 'TASK_HORIZON_FAILURE' if timeout else 'RUNNING'
        terms['terminal']=-5. if reasons else 5. if success_candidate else -1. if timeout else 0.
        result.terms.clear();result.terms.update(terms)
        training_reward=float(sum(terms.values()))
        self.last_reward={'reward':training_reward,'done':done,'terminated':done,'truncated':False,
            'success':False,'training_proxy_success':success_candidate,'reason':reason,'terms':result.terms}
        # These are only legal measurements and training signals; no physical
        # success claims from nominal FK or visual candidates.
        self.last_phase1_step={'episode':int(self.index),'step':self.step,'policy_step':self.reward.steps,
            'q7':q.tolist(),'dq7':dq.tolist(),'q_target7':self.last_q_target,
            'tracking_lag_rad':tracking,'joint_speed_max_rad_s':float(np.max(np.abs(dq))),
            'safety':reasons,'actor_action5':self.last_actor_action,'ik_decision':self.last_decision,
            'contact_sensor_training_terminal_only':dict(self.contact_sensor_last),
            'nominal_tip_down_speed_mm_s':float(nominal_tip_down_speed_m_s*1000),
            'legal_wrist_relative_valid':bool(self.last_actor.wrist_relative_valid),
            'legal_wrist_fresh':bool(self.last_actor.wrist_relative_fresh),
            'legal_global_sensor':dict(self.last_global_diagnostic),
            'legal_reward_sensor_proof':dict(self.last_reward_sensor_proof),
            'reward_progress_reason':self.reward.last_progress_reason,
            'policy_obs30':self.last_policy_obs.tolist(), 'new_geometry_tail6':self.last_policy_obs[18:24].tolist(),'memory_policy_tail6':self.last_policy_obs[24:30].tolist(),
            'a54d_partial':dict(self.a54d_last_diag),
            'contact_pilot_guarded_free_floor_above_plane_m':-0.022,
            'new_geometry':self.new_geometry,'geometry_memory_shadow':self.last_memory,'private_joint_geometry':g,'private_hold_steps':self.private_hold,
            'private_rotation_scoring_only_B':np.cross(private_axis/np.linalg.norm(private_axis),np.array([0.,0.,-1.])).tolist(),
            'train_reward_privileged_scalar_only':True,
            'train_shallow_milestone_reached':False,'train_no_extra_milestone_terminal':True,
            'contact_pilot_hard_max_nominal_insert_m':0.022,
            'legal_radial_m':result.radial_m,'legal_tilt_rad':result.tilt_rad,
            'reward_terms':result.terms,'reward':training_reward,'terminated':done,'truncated':False,
            'reason':reason,'success_claim':False,
            'train_proxy':{'depth_m':private_depth,'depth_reward':reward_depth,
                           'hold_steps':self.private_hold,'success_candidate':success_candidate,
                           'unsafe':bool(reasons),'source':'PRIVATE_GEOMETRY_FORCE_HOLD_NOT_CERTIFIED'},
            'train_shallow_reward':{'depth_delta':reward_depth,'radial_delta':reward_radial,
                                    'milestone_bonus':0.0,'radial_occupancy_reward':shallow.radial_occupancy_reward,
                                    'clearance_weight':shallow.clearance_weight,'misaligned_descent_cost':shallow.misaligned_descent_cost,
                                    'milestone_reached':bool(milestone),
                                    'private_reward_scalar_only':True}}
        if done:
            # 训练环境唯一的特权调用点：为下一回合合成新的近孔初态。
            # 不生成动作、不写 Actor/Critic 观测、不修改运行中孔壁/棒装配。
            next_episode=self.index+1
            q_new, reset_meta=self.fixed_home_target(next_episode)
            self.u._phase1_curriculum_q=torch.as_tensor(q_new,dtype=self.u._anchor.dtype,device=self.u.device)
            self.curriculum_reset_meta.append(reset_meta)
            print('[FR3_NEARHOLE_NEXT_EPISODE_RESET] '+json.dumps(reset_meta,sort_keys=True),flush=True)
            self.final_observation_before_autoreset=x.detach().clone()
        # Passive independent evaluator. The result is not consulted again by
        # this function or by any learner/control logic.
        # Reuse after-step evidence already fetched solely for training reward.
        for key in ('geometry_private','tip_world_private_m','hole_world_private_m',
                    'contact_physx_sensor','evaluation_error','contact_evaluation_error'):
            if key in evidence:self.last_phase1_step[key]=evidence[key]
        if done:
            self.report[-1]['final_private_step']=self.last_phase1_step
            self.report[-1]['episode_reason']=reason

    def audit_reset(self):
        # Legal readiness: encoder hold and an actual sampled observation.
        # No test against the true opening or actual installed peg pose.
        if self.ready or self.last_actor is None or self.last_raw is None:
            raise RuntimeError('LEGAL_HOME_OBSERVATION_NOT_READY')
        q,dq,reasons,tracking=self.legal_encoder_safety()
        if reasons or tracking>.008 or np.max(np.abs(dq))>.04:
            raise RuntimeError('LEGAL_HOME_NOT_STABLE')
        audit={'status':('FIXED_HOME_ENCODER_HOLD_PASS' if os.environ.get('FR3_COURSE')=='fixed_home' else 'NEARHOLE_COURSE_ENCODER_HOLD_PASS'),'course_q7':self.u._phase1_curriculum_q.detach().cpu().numpy().tolist(),
               'tracking_rad':tracking,'max_dq_rad_s':float(np.max(np.abs(dq))),
               'oblique_valid':bool(self.last_actor.oblique_valid),
               'global_sensor_source':str(self.last_global_diagnostic.get('source')),
               'global_sensor_reason':str(self.last_global_diagnostic.get('reason')),
               'oblique_original_reason':self.last_raw['oblique'].get('reason'),
               'wrist_relative_valid':bool(self.last_actor.wrist_relative_valid),
               'private_geometry_not_used':True}
        audit['acquisition_credit_baseline']=self.reward.mark_initial_observation(self.last_actor.values)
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
