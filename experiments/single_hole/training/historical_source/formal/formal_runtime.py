"""Second-gen FR3 real random single-hole PPO Stage0 integration (one environment).

This is NOT an insertion-success trainer. Its first real DGX run establishes
PhysX random reset, legal RGB-D actor data, 5D action/IK and one PPO update.
Contact-insertion training remains blocked until separate contact measurement
and the final task success predicate are physically validated.
"""
from __future__ import annotations
import json, math, time
import numpy as np
import torch
from pathlib import Path
from nominal_fr3_kinematics import NominalFR3Model,quat_rot
from nominal_ik_bridge import solve_action5_to_joints,IKConfig
from action_contract import ActionConfig
from static_precontact_gate import StaticPrecontactGate
from formal_core import StaticCalibration,LegalActorBuilder,AcceptedTargetLatch
from unified_observation import UnifiedObservationV01
from reward_contract import PrivilegedRewardTracker,PrivilegedPhysicsState,RewardConfig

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
            wrist_period_steps=4)
        # link0/world mounting: scene robot root declared at (0,0,0), identity.
        # No body pose from PhysX or hidden camera metadata enters calibration.
        from nominal_wrist_axis_prior import StaticWristMount
        self.static_mount=StaticWristMount()
        c=StaticCalibration(tuple(map(tuple,np.eye(3))), (0.,0.,0.),
                            tuple(map(tuple,self.static_mount.R_link8_cv)))
        self.actor_builder=LegalActorBuilder(c,self.model)
        self.latch=AcceptedTargetLatch()
        self.reward=PrivilegedRewardTracker(RewardConfig())
        q0=u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
        p0,R0=self.model.fk_link8_B(q0)
        # Fixed task workspace, anchored in ROBOT BASE / known robot design, never
        # in per-episode hidden hole pose. Limit is generous enough for ±50mm XY.
        self.action_cfg=ActionConfig(max_xy_step_m=.0006,max_z_step_m=.0004,
            max_tilt_step_rad=.0015,
            workspace_lower_B_m=(.25,-.16,.42),workspace_upper_B_m=(.78,.16,.88),
            no_wrist_safe_nominal_tip_z_B_m=float(geom.HOLE_BASE_WORLD[2]+.025))
        self.ik_cfg=IKConfig(max_joint_step_rad=.012,soft_limit_margin_rad=.035,
            damping=.025,max_position_error_m=.003,max_tilt_error_rad=.012,
            max_condition_number=300.)
        # The original second-gen scene derives nominal peg direction from
        # the STATIC FR3 USD link8 transform.  Reuse that same fixed direction
        # from the wrist mount metadata; it has no per-episode mount truth.
        nominal_down=np.asarray(u.wrist_camera_mount['nominal_tool_down_link8'],dtype=float)
        if (nominal_down.shape!=(3,) or not np.isfinite(nominal_down).all()
                or not (0.999 < np.linalg.norm(nominal_down) < 1.001)):
            raise RuntimeError('NOMINAL_PEG_DIRECTION_STATIC_USD_INVALID')
        self.nominal_q=Gf.Rotation(
            Gf.Vec3d(0.,0.,-1.),
            Gf.Vec3d(*[float(a) for a in nominal_down])).GetQuat()
        self.nominal_R=_rot_quat_Gf(self.nominal_q)
        if np.linalg.norm(self.nominal_R@np.array([0.,0.,-1.])-nominal_down)>1e-6:
            raise RuntimeError('NOMINAL_PEG_DIRECTION_NOT_VALID')
        # Geometry already authored at creation time; no runtime PhysX/USD edits.
        self.reset_manager=StaticPrecontactGate(tuple(geom.HOLE_BASE_WORLD))
        self.index=-1;self.step=0;self.ready=False;self.last_raw=None
        self.last_actor=None;self.last_reward={'reward':0.,'done':False,'success':False,'reason':'SETTLE'}
        self.last_decision=None;self.last_q_target=None;self.last_actor_action=None
        self.report=[];self._last_obs_step=0
    def reset(self):
        self.index+=1
        self.step=0;self.ready=False;self._last_obs_step=0
        self.observer.reset();self.reward.reset()
        q=self.u.robot.data.default_joint_pos[0,self.u.arm_ids].detach().cpu().numpy().astype(float)
        self.latch.reset(q)
        self.last_reward={'reward':0.,'done':False,'success':False,'reason':'RESET_PROOF_PENDING'}
        self.last_actor=None;self.last_raw=None
        # Geometry is RANDOMIZED ONCE during _setup_scene before PhysX starts.
        # Runtime edits to link8/ToolMount can invalidate the articulation tensor view.
        # One PPO episode per Isaac Sim process; different episodes use fresh seeds
        # in separate processes, with policy checkpoints carried between them.
        if self.index != 0:
            raise RuntimeError('NEW_RANDOM_EPISODE_REQUIRES_NEW_PHYSICS_PROCESS')
        private=self.u.episode_truth  # PRIVATE reset/scorer only, never Actor/IK
        from physical_episode_reset import EpisodeSpec
        spec=EpisodeSpec(
            episode=self.index, seed=int(self.args.seed),
            hole_center_w_m=tuple(float(v) for v in private['hole_center_world_m']),
            mount_offset_link8_xy_m=tuple(float(v) for v in private['mount_xy_in_link8_m']),
            mount_roll_pitch_deg=tuple(float(v) for v in private['mount_roll_pitch_deg']),
        )
        status=self.reset_manager.begin_preauthored(self.index,spec.seed,spec)
        # Deliberately NO hole_port.move or peg_port.move after PhysX starts.
        self.report.append({'episode':self.index,'seed':spec.seed,
                            'private_reset_params_for_audit_only':{
                              'hole_w':spec.hole_center_w_m,'mount_xy_link8':spec.mount_offset_link8_xy_m,
                              'mount_tilt_deg':spec.mount_roll_pitch_deg},
                            'reset_status':status,'policy_rollout_started':False})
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
                    tip_offset_link8_m=(0.,0.,.04),
                    wrist_relative_valid=obs.wrist_relative_valid,
                    wrist_relative_age_s=float(self.last_raw['wrist'].get('relative_age_s',-1)) if obs.wrist_relative_valid else float('inf'),
                    wrist_estimated_radial_m=obs.wrist_radial_m,
                    wrist_estimated_tilt_rad=obs.wrist_tilt_rad)
                # This 0.25-rad budget is ONLY the already constrained Stage0
                # non-contact rollout envelope (0.10 rad before the existing
                # 0.35-rad measured-q abort). It is not a final-task joint limit.
                anchor=self.u._anchor[0,self.u.arm_ids].detach().cpu().numpy().astype(float)
                proposed=np.asarray(d.q_target,dtype=float)
                envelope_hold=bool(d.status=='JOINT_TARGET_READY' and
                    np.max(np.abs(proposed-anchor)) > 0.25)
                status='STAGE0_TARGET_ENVELOPE_HOLD' if envelope_hold else d.status
                qtar,_=self.latch.accept(decision_status=status,q_target7=d.q_target)
                self.last_decision={'status':status,
                    'motion_reason':'STAGE0_NONCONTACT_BUDGET' if envelope_hold else d.motion_reason,
                    'tracking_lag_rad':tracking_lag,
                    'contact_descent_allowed':False if envelope_hold else d.contact_descent_allowed,
                    'max_abs_joint_step_rad':0.0 if envelope_hold else d.max_abs_joint_step_rad}
        self.last_q_target=qtar.tolist()
        u=self.u
        u._ref=u._anchor.clone()
        u._ref[0,u.arm_ids]=torch.as_tensor(qtar,dtype=u._ref.dtype,device=u.device)
        # Reuse the second-gen previously exercised PI+implicit-PD actuation.
        error=u._ref[:,u.arm_ids]-u.robot.data.joint_pos[:,u.arm_ids]
        step=torch.clamp(1.0*.05*error,-.004,.004)
        u._bias[:,u.arm_ids]=torch.clamp(u._bias[:,u.arm_ids]+step,-.12,.12)
        u._pd_target=u._ref.clone();u._pd_target[:,u.arm_ids]+=u._bias[:,u.arm_ids]
    def observe(self):
        if self.step==0 or self._last_obs_step==self.step:
            return torch.zeros((1,42),dtype=torch.float32,device=self.u.device) if self.last_actor is None else torch.as_tensor(self.last_actor.values,device=self.u.device).reshape(1,42)
        self._last_obs_step=self.step
        u=self.u
        qdq=torch.cat((u.robot.data.joint_pos[:,u.arm_ids],u.robot.data.joint_vel[:,u.arm_ids]),dim=-1)[0].detach().cpu().numpy()
        data={}
        for name in ('oblique','wrist'):
            camera=u.rgbd_cameras[name]
            rgb=camera.data.output['rgb'][0].detach().cpu().numpy().copy()
            depth=camera.data.output['distance_to_image_plane'][0].detach().cpu().numpy().copy()
            k=camera.data.intrinsic_matrices[0].detach().cpu().numpy().copy()
            data[name]=(rgb,depth,k,int(camera.frame[0].item()))
        o,w=data['oblique'],data['wrist']
        raw=self.observer.observe(step=self.step,qdq14=qdq,
            oblique_rgb=o[0],oblique_depth_m=o[1],oblique_K=o[2],oblique_healthy=True,oblique_frame=o[3],
            wrist_rgb=w[0],wrist_depth_m=w[1],wrist_K=w[2],wrist_healthy=True,wrist_frame=w[3])
        self.last_raw=raw
        self.last_actor=self.actor_builder.build(raw)
        return torch.as_tensor(self.last_actor.values,dtype=torch.float32,device=u.device).reshape(1,42)
    def private_reward_after_step(self):
        # Retain original 5D dynamic test safety bounds, now with FIRST-CAUSE
        # evidence saved before any exception (including the settle phase).
        u=self.u
        q=u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
        dq=u.robot.data.joint_vel[0,u.arm_ids].detach().cpu().numpy().astype(float)
        problems=[]
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            problems.append('ENCODER_NONFINITE')
        if np.isfinite(dq).all() and float(np.max(np.abs(dq)))>1.5:
            problems.append('JOINT_SPEED_GT_1P5_RAD_S')
        anchor=u._anchor[0,u.arm_ids].detach().cpu().numpy().astype(float)
        if np.isfinite(q).all() and np.max(np.abs(q-anchor))>0.35:
            problems.append('JOINT_DEVIATION_GT_0P35_RAD')
        fk_mm=rot_deg=float('nan')
        if np.isfinite(q).all():
            bp=u.robot.data.body_link_pos_w[0,self.base_id].detach().cpu().numpy().astype(float)
            ep=u.robot.data.body_link_pos_w[0,self.end_id].detach().cpu().numpy().astype(float)
            bq=u.robot.data.body_link_quat_w[0,self.base_id].detach().cpu().numpy().astype(float)
            eq=u.robot.data.body_link_quat_w[0,self.end_id].detach().cpu().numpy().astype(float)
            Rb=quat_rot(bq)
            true_pos=Rb.T@(ep-bp)
            true_rot=Rb.T@quat_rot(eq)
            pred_pos,pred_rot=self.model.fk_link8_B(q)
            fk_mm=float(np.linalg.norm(pred_pos-true_pos)*1000)
            rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(pred_rot.T@true_rot)-1)*.5,-1,1))))
            if fk_mm>5.:problems.append('NOMINAL_FK_POS_GT_5MM')
            if rot_deg>1.:problems.append('NOMINAL_FK_ROT_GT_1DEG')
        if problems:
            diagnostic={'step':self.step,'triggered_checks':problems,
                'q7':q.tolist(),'dq7':dq.tolist(),
                'last_accepted_target_q7':self.last_q_target,
                'anchor_q7':anchor.tolist(),
                'measured_minus_anchor_q7':(q-anchor).tolist(),
                'tracking_error_q7':(q-np.asarray(self.latch.target,dtype=float)).tolist(),
                'max_abs_measured_speed_rad_s':float(np.max(np.abs(dq))),
                'fk_error_mm':fk_mm,'fk_error_deg':rot_deg,
                'mode':'SETTLE' if not self.ready else 'PPO'}
            self.report[-1]['first_safety_trigger']=diagnostic
            raise RuntimeError('FORMAL_SAFETY_ABORT:'+','.join(problems))
        if not self.ready:
            self.last_reward={'reward':0.,'done':False,'success':False,'reason':'SETTLE'}
            return
        spec=self.reset_manager.private_spec
        u=self.u
        link=int(u.link8_ids[0])
        pos=u.robot.data.body_link_pos_w[0,link].detach().cpu().numpy().astype(float)
        quat=u.robot.data.body_link_quat_w[0,link].detach().cpu().numpy().astype(float)
        R=quat_rot(quat)
        rx,ry=np.deg2rad(spec.mount_roll_pitch_deg)
        cx,sx=np.cos(rx),np.sin(rx);cy,sy=np.cos(ry),np.sin(ry)
        Rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]]);Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        Rpeg=R@self.nominal_R@Rx@Ry
        tip=pos+R@np.r_[spec.mount_offset_link8_xy_m,0.]+Rpeg@np.array([0.,0.,-.04])
        axis=Rpeg@np.array([0.,0.,-1.])
        hole=np.asarray(spec.hole_center_w_m,float)
        radial=float(np.linalg.norm((tip-hole)[:2]));gap=float(tip[2]-hole[2]);depth=max(0.,-gap)
        tilt=float(np.arccos(np.clip(axis@np.array([0,0,-1.]),-1,1)))
        # Stage0 never claims verified contact: success gate disabled until a
        # separate real collision/force audit, but dense physical reward trains.
        s=PrivilegedPhysicsState(radial_error_m=radial,axial_gap_m=gap,axis_tilt_rad=tilt,
            entry_center_offset_m=radial,physical_insertion_depth_m=depth,
            physics_valid=True,collision_response_audited=False,severe_collision=False,
            bottom_collision=False,wall_penetration_m=0.)
        if tip[2]<hole[2]+.015:
            raise RuntimeError('PRECONTACT_GUARD_TRUE_PEG_TOO_CLOSE_STOP')
        self.last_reward=self.reward.step(s)
    def audit_reset(self):
        """Stage0 precontact-only gate: static USD colliders and actual Oblique RGB-D.

        Does NOT claim PhysX contact response, and NEVER queries raycasts.
        All private seed/pose values are scorer-only, not Actor/IK inputs.
        """
        if self.ready:
            raise RuntimeError('DUPLICATE_PRECONTACT_AUDIT')
        if self.step<4 or self.last_actor is None or self.last_raw is None:
            raise RuntimeError('PRECONTACT_CAMERA_NOT_WARMED')
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        stage=self.constants['stage']
        spec=self.reset_manager.private_spec
        hole=stage.GetPrimAtPath('/World/envs/env_0/Hole')
        wall=stage.GetPrimAtPath('/World/envs/env_0/Hole/Wall')
        bottom=stage.GetPrimAtPath('/World/envs/env_0/Hole/BottomPlate')
        peg=stage.GetPrimAtPath(self.constants['mount_path']+'/PegCollider')
        mount=stage.GetPrimAtPath(self.constants['mount_path'])
        checks=self.u.usd_checks
        usdbase=bool(
            hole.IsValid() and wall.IsValid() and bottom.IsValid() and peg.IsValid()
            and not hole.HasAPI(UsdPhysics.RigidBodyAPI)
            and wall.HasAPI(UsdPhysics.MeshCollisionAPI)
            and str(UsdPhysics.MeshCollisionAPI(wall).GetApproximationAttr().Get())=='none'
            and not wall.HasAPI(UsdPhysics.RigidBodyAPI)
            and peg.HasAPI(UsdPhysics.CollisionAPI)
            and not peg.HasAPI(UsdPhysics.RigidBodyAPI)
            and checks.get('all_wall_colliders_enabled') is True
            and checks.get('peg_collider_enabled') is True
            and checks.get('wall_triangle_count',0)>500
        )
        for p in (wall,bottom,peg):
            if p.IsValid() and p.HasAPI(UsdPhysics.CollisionAPI):
                a=UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr()
                if a and a.Get() is False:
                    usdbase=False
            else:
                usdbase=False
        center=np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default())
            .GetLocalToWorldTransform(hole).Transform(Gf.Vec3d(0,0,0)),float) if hole.IsValid() else np.full(3,np.nan)
        hole_origin_error=float(np.linalg.norm(center-np.asarray(spec.hole_center_w_m)))
        usd_mount_error=float('inf');usd_mount_rot_error_deg=float('inf')
        if mount.IsValid() and mount.IsA(UsdGeom.Xform):
            ops=UsdGeom.Xformable(mount).GetOrderedXformOps()
            trans=[op for op in ops if 'translate' in op.GetOpName()]
            rots=[op for op in ops if 'orient' in op.GetOpName()]
            if len(trans)==1 and len(rots)==1:
                xyz=np.asarray(trans[0].Get(),float)
                usd_mount_error=float(np.linalg.norm(xyz-np.r_[spec.mount_offset_link8_xy_m,0.]))
                rx,ry=spec.mount_roll_pitch_deg
                expect=(Gf.Rotation(self.nominal_q)
                   * Gf.Rotation(Gf.Vec3d(1,0,0),float(rx))
                   * Gf.Rotation(Gf.Vec3d(0,1,0),float(ry))).GetQuat()
                actual=rots[0].Get()
                def quatarr(q):
                    v=q.GetImaginary()
                    return np.array([float(q.GetReal()),float(v[0]),float(v[1]),float(v[2])])
                qa,qe=quatarr(actual),quatarr(expect)
                qa/=np.linalg.norm(qa);qe/=np.linalg.norm(qe)
                usd_mount_rot_error_deg=float(np.degrees(2*np.arccos(np.clip(abs(qa@qe),0,1))))
        usd_ok=bool(usdbase and hole_origin_error<1e-6
            and usd_mount_error<1e-7 and usd_mount_rot_error_deg<.01)
        ob=self.last_raw['oblique']
        image_error=float(np.linalg.norm(np.asarray(ob['center_world_m'])[:2]
            -np.asarray(spec.hole_center_w_m)[:2])) if ob['valid'] else float('inf')
        visual_ok=bool(ob['valid'] and ob['fresh'] and image_error<.005)
        audit={'usd_static_collision_authored':usd_ok,
               'usd_hole_origin_error_m':hole_origin_error,
               'usd_mount_translation_error_m':usd_mount_error,
               'usd_mount_rotation_error_deg':usd_mount_rot_error_deg,
               'oblique_vs_private_hole_xy_error_m':image_error,
               'visual_ok':visual_ok,
               'physical_collision_response_tested':False,
               'physical_collision_response_proven':False,
               'ray_query_used':False,
               'PPO_stage':'PRECONTACT_ONLY'}
        self.report[-1]['precontact_scene_audit']=audit
        # Does not relax control-time proximity guard or episode termination.
        self.reset_manager.confirm_precontact(usd_ok,visual_ok)
        self.ready=True
        self.report[-1]['reset_status']=self.reset_manager.status
        self.report[-1]['policy_rollout_started']=True
        return audit
