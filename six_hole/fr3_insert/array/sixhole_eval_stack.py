"""Frozen E action/IK stack with legal six-hole observations and isolated evaluator."""
import os, time, json, numpy as np, torch
from pathlib import Path
from phase1a_runtime import FormalStack
from formal_core import ActorFeatures
from sixhole_online_perception import OnlinePerception
from sixhole_private_score import score
from legal_training_reward import HORIZON,FIXED_HOME_Q7
from sixhole_runtime import plate_forces
from fr3_sim.perception.rgbd_health import inspect_rgbd_frame

class SixHoleStack(FormalStack):
    def __init__(self,u,geom,constants,args,target_id):
        super().__init__(u,geom,constants,args)
        self.perception=OnlinePerception(self.model,target_id);self.target_id=target_id
        self.perception.adapter.memory=self.geometry_memory # exact frozen E memory object
    def reset(self):
        super().reset();self.perception.reset();self.policy_steps=0;self.capture_count=0;self.capture_reasons=set()
    def observe(self):
        if self.step==0 or self._last_obs_step==self.step:
            return torch.zeros((1,30),dtype=torch.float32,device=self.u.device) if self.last_policy_obs is None else torch.as_tensor(self.last_policy_obs,dtype=torch.float32,device=self.u.device).reshape(1,30)
        self._last_obs_step=self.step;u=self.u;t=time.perf_counter()
        qdq=torch.cat((u.robot.data.joint_pos[:,u.arm_ids],u.robot.data.joint_vel[:,u.arm_ids]),dim=-1)[0].detach().cpu().numpy()
        data={}
        for n in ('top','oblique','wrist'):
            cam=u.rgbd_cameras[n];rgb=cam.data.output['rgb'][0].detach().cpu().numpy();dep=cam.data.output['distance_to_image_plane'][0].detach().cpu().numpy();K=cam.data.intrinsic_matrices[0].detach().cpu().numpy();frame=int(cam.frame[0].item())
            data[n]=(dep,K,frame,bool(inspect_rgbd_frame(rgb,dep)['healthy']))
        v=self.perception.step(qdq,data);x=v['obs30'];e=v['geometry'];m=v['memory'];sel=v['selection']
        self.last_policy_obs=x;self.new_geometry=e;self.last_memory=m
        # Original E pre_physics uses last_actor for contact permission, not the
        # 30D memory tail. Construct the same tip-proxy radial and axis angle
        # from the accepted target-specific Wrist geometry (never an anchor alone).
        wv=bool(e.get('valid'));rad=tilt=float('nan')
        if wv:
            peg=e['peg'];hole=e['hole'];axis=np.asarray(peg['axis_toward_hole_nominal_signed_cv'],float);axis/=np.linalg.norm(axis);n=np.asarray(hole['axis'],float);n/=np.linalg.norm(n)
            rel=np.asarray(hole['center'])-np.asarray(peg['visible_surface_near_end_proxy_xyz_m']);rad=float(np.linalg.norm(rel-(rel@n)*n));tilt=float(np.arccos(np.clip(axis@n,-1,1)))
        core=np.zeros(42,np.float32);core[:14]=qdq
        if v['coarse_available']:core[14:17]=np.asarray(sel['target_world_m'])/.1;core[32]=1;core[40]=int(v['coarse_fresh'])
        if wv:
            core[17:20]=rel/.04;core[20:23]=np.asarray(peg['visible_surface_near_end_proxy_xyz_m'])/.2;core[23:26]=axis;core[26:29]=np.asarray(hole['center'])/.2;core[29:32]=n;core[33:36]=1;core[41]=1
        self.last_actor=ActorFeatures(core,wv,wv,rad,tilt,bool(v['coarse_fresh']),(bool(v['coarse_fresh']),wv,wv,wv))
        self.last_raw={'wrist':{'relative_age_s':0. if wv else -1.,'relative_valid':wv},'oblique':{'valid':bool(v['coarse_available']),'fresh':bool(v['coarse_fresh']),'reason':sel.get('reason')}}
        self.last_absolute_obs54=np.r_[core,np.zeros(12,np.float32)]
        self.last_global_diagnostic=dict(source=sel.get('source'),reason=sel.get('reason'),coarse_fresh=bool(v['coarse_fresh']),coarse_available=bool(v['coarse_available']),anchor=v['anchor'],conflict=v['conflict'],independent_fixed=bool(v['independent_fixed'] and v['independent_fixed']['valid']),independent_fixed_detail=v['independent_fixed'],source_diagnostics=v['source_diagnostics'],arrays=v['arrays'],identity_invalid=v['identity_invalid'],fixed_conflict_count=v['fixed_conflict_count'],frames=v['frames'],fresh=v['fresh'],latency_ms=(time.perf_counter()-t)*1000)
        # Bounded diagnostic capture only; files never read by controller.
        reason=(sel.get('reason'),m.get('perception_gate',{}).get('wrist_status'),bool(v['conflict']))
        new_reason=reason not in self.capture_reasons
        if self.capture_count<24 and (self.capture_count<2 or (self.step%200==0) or (new_reason and (v['conflict'] or m.get('perception_gate',{}).get('raw_wrist_valid')))):
            out=Path(os.environ['FR3_OUTPUT']).parent/'sensor_samples';out.mkdir(exist_ok=True)
            name=f'frame_{self.step:05d}.npz';payload={'qdq14':qdq,'target_id':np.array(self.target_id)}
            for n,(dep,K,frame,health) in data.items():payload.update({n+'_depth_m':dep,n+'_K':K,n+'_frame':np.array(frame),n+'_healthy':np.array(health)})
            np.savez_compressed(out/name,**payload);self.capture_count+=1;self.capture_reasons.add(reason);self.last_global_diagnostic['sample_file']='sensor_samples/'+name
        return torch.as_tensor(x,dtype=torch.float32,device=u.device).reshape(1,30)
    def audit_reset(self):
        # Same encoder-only HOME acceptance, not a privileged reset.
        q,dq,reasons,lag=self.legal_encoder_safety()
        if reasons or lag>.008 or np.max(np.abs(dq))>.04 or self.last_policy_obs is None or np.max(np.abs(q-np.asarray(FIXED_HOME_Q7)))>.0081:raise RuntimeError('FIXED_HOME_NOT_STABLE')
        if not any(self.last_policy_obs[i]>.5 for i in (17,23,28)):raise RuntimeError('NO_LEGAL_TARGET_AT_HOME')
        self.ready=True;self.report[-1].update(reset_status='FIXED_HOME_ENCODER_HOLD_PASS',policy_rollout_started=True,legal_reset_audit=dict(private_geometry_not_used=True,tracking_rad=lag,max_dq_rad_s=float(np.max(np.abs(dq)))))
    def private_reward_after_step(self):
        if self._last_scored_step==self.step:return
        self._last_scored_step=self.step
        q,dq,reasons,lag=self.legal_encoder_safety()
        if not self.ready:
            if reasons:raise RuntimeError('HOME_SETTLE_UNSAFE '+str(reasons))
            self.last_reward=dict(reward=0.,terminated=False,truncated=False,done=False);return
        # No reward learning. Only independent terminal and trace, after execution.
        self.policy_steps+=1;self.observe();u=self.u
        if not any(self.last_policy_obs[i]>.5 for i in (17,23,28)):reasons.append('LEGAL_TARGET_INFORMATION_LOST_ABORT')
        f=plate_forces(u,.05)
        p,R=self.model.fk_link8_B(q);tip=p+R@np.asarray(self.nominal_tip_offset_link8_m);z=float(tip[2]);speed=0. if self._last_contact_nominal_tip_z is None else max(0.,(self._last_contact_nominal_tip_z-z)/.05);self._last_contact_nominal_tip_z=z
        if z<float(self.geom.HOLE_BASE_WORLD[2])+.020 and speed>.008:reasons.append('CONTACT_PILOT_Z_SPEED_GT_8MM_S_ABORT')
        # Private geometry only here. Never write these values into observation, memory, IK or action mapping.
        oracle=u.measure_peg_tip_oracle();holes=u.episode_truth['all_hole_centers_private_m'];assert int(u.episode_truth['target_id'])==self.target_id
        terminal=score(oracle['tip_world_xyz_m'],oracle['peg_axis_world_xyz'],holes,self.target_id,f,reasons,float(np.max(np.abs(dq))),self.private_hold,self.policy_steps,HORIZON)
        reasons=terminal['reasons'];g=terminal['geometry'];gs=terminal['all_geometry'];wrong=terminal['wrong'];self.private_hold=terminal['hold'];success=terminal['success'];done=terminal['done'];reason=terminal['reason']
        self.last_reward=dict(reward=0.,terminated=done,truncated=False,done=done,success=success,reason=reason)
        self.last_phase1_step=dict(policy_step=self.policy_steps,q7=q.tolist(),dq7=dq.tolist(),tracking_lag_rad=lag,actor_action5=self.last_actor_action,ik_decision=self.last_decision,q_target7=self.last_q_target,safety=reasons,contact=f,nominal_tip_down_speed_mm_s=speed*1000,private_joint_geometry=g,private_all_hole_geometry=gs,wrong_hole_ids=wrong,private_hold_steps=self.private_hold,success=success,terminated=done,truncated=False,reason=reason,post_obs30=self.last_policy_obs.tolist(),legal_global=self.last_global_diagnostic,legal_wrist=self.new_geometry,legal_memory=self.last_memory)
