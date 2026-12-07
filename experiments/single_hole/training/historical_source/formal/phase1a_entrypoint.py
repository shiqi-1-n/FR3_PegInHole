"""Strict legal-reward PPO, fixed home, private evidence is passive."""
from __future__ import annotations
import json, traceback, os
from pathlib import Path
from active_visual_features import OBS_DIM
import numpy as np
import torch


def _value(actor,obs):
    if tuple(obs.shape)!=(OBS_DIM,) or not torch.isfinite(obs).all():
        raise RuntimeError('PHASE1A_LEGAL_OBS_INVALID')
    with torch.no_grad():
        return float(actor.critic(obs.reshape(1,OBS_DIM))[0,0].detach().cpu().item())


def run_phase1a(args,cfg_class,env_class,rgbd_rig,geom,mount_path,simulation_app):
    import gymnasium as gym
    import omni.usd
    from phase1a_runtime import FormalStack
    from phase1a_gae import compute_gae
    from ppo_core import ActorCritic,PPOTrainer
    run_path=Path(args.output)
    run_path.parent.mkdir(parents=True,exist_ok=True)
    root=run_path.parent
    result={'mode':'PHASE1A_STRICT_LEGAL_ACTIVE_PERCEPTION_PPO_TRAINING',
        'status':'ERROR','seed':int(args.seed),'no_oracle_control':True,
        'fixed_home_no_episode_truth':True,'reward_and_termination_sensor_only':True,
        'static_random_geometry_only_once_per_process':True,
        'collision_response_audited':False,'penetration_sensor_available':False,
        'physical_insertion_success_certified':False,
        '54d_legal_actor_critic_only':True,'5d_ppo_policy_actuation':True,
        'ppo_updates':[],'episodes':[],'rollout_summary':{}}
    env=None
    trace=None
    try:
        total_steps=int(os.environ.get('PHASE1A_TOTAL_STEPS','256'))
        rollout_steps=int(os.environ.get('PHASE1A_ROLLOUT_STEPS','128'))
        if not (128 <= total_steps <= 4096 and 64 <= rollout_steps <= 512
                and total_steps%rollout_steps==0):
            raise ValueError('PHASE1A_STEP_BUDGET_INVALID')
        cfg=cfg_class();cfg.scene.num_envs=1;cfg.seed=int(args.seed)
        cfg.sim.device=args.device or 'cuda:0';cfg.sim.gravity=(0,0,-9.81)
        # Only Gym metadata changes: the pinned 7DOF PhysX scene is unchanged.
        cfg.observation_space=OBS_DIM
        name='FR3-V2-Phase1A-StrictLegalPPO'
        gym.register(id=name,entry_point=f'__main__:{env_class.__name__}',disable_env_checker=True)
        env=gym.make(name,cfg=cfg);u=env.unwrapped
        # Read-only startup contract against the already PhysX-PASSED 7DOF scene.
        # This check never feeds masses or private geometry to Actor/IK.
        from flange_phase1a_contract import validate_flange_for_phase1a
        topology=validate_flange_for_phase1a(u)
        result['flange_7dof_startup_proof']=topology
        print('[FR3_FLANGE_PPO_STARTUP] '+json.dumps(topology,sort_keys=True),flush=True)
        if set(u.rgbd_cameras)!={'top','oblique','wrist'}:
            raise RuntimeError('PHASE1A_REQUIRED_CAMERAS_MISSING')
        if u.wrist_camera_mount is None or u.wrist_camera_mount['preset']!='compact_up20':
            raise RuntimeError('PHASE1A_WRIST_CONFIG_INVALID')
        if u.peg_contact_sensor is None:
            raise RuntimeError('PHASE1A_PHYSX_CONTACT_SENSOR_MISSING')
        u.configure_fixed_rgbd_views()
        stack=FormalStack(u,geom,{'stage':omni.usd.get_context().get_stage(),
            'ob_eye':rgbd_rig['oblique'][0], 'ob_target':rgbd_rig['oblique'][1],
            'top_eye':rgbd_rig['top'][0], 'top_target':rgbd_rig['top'][1],
            'mount_path':mount_path},args)
        u._formal_stack=stack
        # Independent from scene randomization, explicitly passed by host.
        policy_rng=int(os.environ['PHASE1A_POLICY_RNG_SEED'])
        if not 0<=policy_rng<2**31: raise ValueError('POLICY_RNG_INVALID')
        torch.manual_seed(policy_rng)
        result['independent_policy_rng_seed']=policy_rng
        actor=ActorCritic(obs_dim=OBS_DIM).to(u.device)
        trainer=PPOTrainer(actor)
        warm=Path('/eno/formal/latest_phase1a_pilot_checkpoint.pt')
        if warm.is_file():
            ckpt=torch.load(warm,map_location=u.device,weights_only=True)
            if ckpt.get('task')=='FR3_V2_PHASE1A_ACTIVE_PERCEPTION_PPO_V22':
                actor.load_state_dict(ckpt['policy_state_dict'],strict=True)
                trainer.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                result['init_checkpoint']='ACTIVE_PERCEPTION_V22_CONTINUE'
            else: raise RuntimeError('UNAPPROVED_CHECKPOINT_TASK')
        else: result['init_checkpoint']='FRESH_ACTIVE_PERCEPTION_POLICY'
        print('[FR3_LEGAL_INITIAL_POLICY] '+result['init_checkpoint'],flush=True)
        obs,info=env.reset(seed=int(args.seed))
        # Isaac reset may touch the global RNG. Reestablish independent stream.
        torch.manual_seed(policy_rng ^ 0x1265A3D1)
        # Fixed home settling uses only q/dq and the target latch. No true
        # standoff, link pose comparison, privileged contact or hole match.
        def settle_and_audit(obs):
            stable=0
            for k in range(100):
                obs,rew,term,trunc,info=env.step(torch.zeros((1,5),device=u.device))
                q,dq,reasons,tracking=stack.legal_encoder_safety()
                if reasons or bool(term.any()) or bool(trunc.any()):
                    raise RuntimeError('LEGAL_FIXED_HOME_SETTLE_FAILED')
                stable=stable+1 if tracking<=.008 and np.max(np.abs(dq))<=.04 else 0
                if stable>=8: break
            if stable<8: raise RuntimeError('LEGAL_FIXED_HOME_NOT_STABLE')
            proof=stack.audit_reset()
            x=obs['policy'][0].detach().clone().float()
            if not bool(torch.isfinite(x).all().item()): raise RuntimeError('LEGAL_INITIAL_OBS_INVALID')
            return x,proof
        x,proof=settle_and_audit(obs)
        # Initial blindness is a VALID POMDP state. PPO must learn whether and
        # how its own motion improves observability; never require a truth pose.
        print('[FR3_ACTIVE_SENSOR_HOME] '+json.dumps(proof,sort_keys=True),flush=True)
        print('[FR3_LEGAL_FIXED_HOME_READY] '+json.dumps(proof,sort_keys=True),flush=True)
        trace=(root/'transition_private.jsonl').open('w',encoding='utf8')
        accepted=holds=physical_motion_samples=physx_contact_samples=0
        train_depth_nonzero_steps=train_proxy_successes=descent_allowed_steps=0
        train_depth_max_mm=-1e9; reward_sum=0.0; wrist_relative_valid_steps=0
        reasons={};motion_reasons={};fresh_count=0;raw_down=0;executed_down=0;visual_depth_max=None
        partial_cue_steps=0;coarse_valid_steps=0;all_blind_steps=0
        first_q=None;last_q=None;last_true_depth=None;actual_down_steps=0;actual_inside_steps=0;min_true_radial_mm=None
        for batch_idx in range(total_steps//rollout_steps):
            old_obs=[];old_z=[];old_lp=[];values=[];next_values=[]
            rewards=[];terms=[];truncs=[]
            for step_idx in range(rollout_steps):
                if not stack.ready:
                    raise RuntimeError('PHASE1A_POLICY_STEP_BEFORE_AUDIT')
                if tuple(x.shape)!=(OBS_DIM,) or not torch.isfinite(x).all():
                    raise RuntimeError('PHASE1A_PPO_ACTOR_54D_INVALID')
                a,z,logp,value=actor.act(x.unsqueeze(0))
                # IsaacLab steps physics, scores legal observations in _get_dones,
                # then (only on terminal) auto-resets. End observation captured
                # inside scorer BEFORE auto-reset for correct bootstrap.
                next_obs,r,terminated,truncated,info=env.step(a)
                t=bool(terminated.reshape(-1)[0].item())
                tr=bool(truncated.reshape(-1)[0].item())
                if t and tr:raise RuntimeError('PHASE1A_DOUBLE_DONE_INVALID')
                reward=float(r.reshape(-1)[0].detach().cpu())
                report=stack.last_phase1_step
                if not isinstance(report,dict) or 'reward_terms' not in report:
                    raise RuntimeError('PHASE1A_PRIVATE_PHYSX_SCORE_MISSING')
                if t!=bool(report['terminated']) or tr!=bool(report['truncated']):
                    raise RuntimeError('PHASE1A_ENV_TERMINAL_MDP_MISMATCH')
                if t or tr:
                    final=stack.final_observation_before_autoreset
                    if final is None or tuple(final.shape)!=(1,OBS_DIM):
                        raise RuntimeError('PHASE1A_FINAL_OBSERVATION_NOT_CAPTURED_BEFORE_RESET')
                    val2=_value(actor,final[0])
                else:
                    val2=_value(actor,next_obs['policy'][0])
                old_obs.append(x.detach().cpu().numpy().copy())
                old_z.append(z[0].detach().cpu().numpy().copy())
                old_lp.append(float(logp[0].detach().cpu()))
                values.append(float(value[0].detach().cpu()))
                next_values.append(val2)
                rewards.append(reward);terms.append(t);truncs.append(tr)
                reward_sum+=reward
                pxy=report.get('train_proxy') or {}
                partial_cue_steps+=int(bool(np.max(x[44::6].detach().cpu().numpy())>0)
                    or bool(np.max(x[47::6].detach().cpu().numpy())>0))
                coarse_valid_steps+=int(float(x[32])>.5 and float(x[40])>.5)
                all_blind_steps+=int(not (float(x[32])>.5 or float(x[35])>.5))
                true_depth=(report.get('geometry_private') or {}).get('depth_m')
                if true_depth is not None:
                    train_depth_max_mm=max(train_depth_max_mm,1000*float(true_depth))
                    actual_inside_steps+=int(float(true_depth)>0)
                    if last_true_depth is not None: actual_down_steps+=int(float(true_depth)-last_true_depth>0.00002)
                    last_true_depth=float(true_depth)
                else: last_true_depth=None
                true_radial=(report.get('geometry_private') or {}).get('radial_m')
                if true_radial is not None: min_true_radial_mm=min(1000*float(true_radial),min_true_radial_mm if min_true_radial_mm is not None else 1e9)
                if abs(float(pxy.get('depth_reward',0.)))>1e-12: train_depth_nonzero_steps+=1
                if pxy.get('success_candidate'):train_proxy_successes+=1
                if report['ik_decision'].get('contact_descent_allowed'):descent_allowed_steps+=1
                if report.get('legal_wrist_relative_valid'):
                    wrist_relative_valid_steps+=1
                decision=report['ik_decision']['status']
                mr=report['ik_decision'].get('motion_reason','UNKNOWN')
                motion_reasons[mr]=motion_reasons.get(mr,0)+1
                fresh_count+=int(bool(report.get('legal_wrist_fresh')))
                raw_down+=int(float(a[0,2])<0)
                executed_down+=int(decision=='JOINT_TARGET_READY' and report['ik_decision'].get('contact_descent_allowed',False))
                vd=pxy.get('depth_m')
                if vd is not None: visual_depth_max=max(1000*float(vd),visual_depth_max if visual_depth_max is not None else -1e9)
                reasons[decision]=reasons.get(decision,0)+1
                if decision=='JOINT_TARGET_READY':accepted+=1
                else:holds+=1
                f=report['contact_physx_sensor']
                if f.get('wall_force_N',0)>0.2 or f.get('bottom_force_N',0)>0.5:
                    physx_contact_samples+=1
                q=np.asarray(report['q7'],float)
                if first_q is None:first_q=q.copy()
                if last_q is not None and np.max(np.abs(q-last_q))>2e-5:
                    physical_motion_samples+=1
                last_q=q.copy()
                # Private JSONL contains truth ONLY in run archive, never obs.
                trace.write(json.dumps({'global_step':batch_idx*rollout_steps+step_idx,
                    'scene_seed':int(args.seed),'static_hole_mount_not_resampled':True,
                    'actor_obs54':x.detach().cpu().tolist(),
                    'ppo_raw_action5':a[0].detach().cpu().tolist(),
                    'ppo_latent_z5':z[0].detach().cpu().tolist(),
                    'old_logp':old_lp[-1],'value_t':values[-1],
                    'value_tp1':val2, **report},ensure_ascii=False,default=str)+'\n')
                if t or tr:
                    # App has automatically reset the same hole/mount geometry.
                    # Epoch is NOT a new randomized physics scene.
                    result['episodes'].append({'episode_ended_by':report['reason'],
                        'after_policy_step':batch_idx*rollout_steps+step_idx+1,
                        'fixed_home_episode':True,
                        'physics_success_certified':False,
                        'training_proxy_success_candidate':bool(report.get('train_proxy',{}).get('success_candidate'))})
                    # Reset teleportation must NOT inflate real policy motion.
                    last_q=None;last_true_depth=None
                    x,pr=settle_and_audit(next_obs)
                    print('[PHASE1A_RESET_SAME_GEOMETRY] '+json.dumps({
                        'episode':stack.index,'seed':args.seed,
                        'status':stack.report[-1]['reset_status']},ensure_ascii=False),flush=True)
                else:
                    x=next_obs['policy'][0].detach().clone().float()
            adv,ret=compute_gae(rewards,values,next_values,terms,truncs,
                gamma=trainer.cfg.gamma,gae_lambda=trainer.cfg.gae_lambda)
            update=trainer.update(old_obs,old_z,old_lp,ret,adv)
            result['ppo_updates'].append(update)
            trace.flush()
            print('[PHASE1A_REAL_PHYSX_PPO_UPDATE] '+json.dumps({
                'batch':batch_idx,'seed':args.seed,'update':update,
                'action_ready':accepted,'hold_or_reject':holds,
                'physx_contact_sensor_positive_samples':physx_contact_samples,
                'physical_joint_movement_sample_pairs':physical_motion_samples,
                'partial_cue_steps':partial_cue_steps,
                'coarse_valid_steps':coarse_valid_steps,
                'all_blind_steps':all_blind_steps},ensure_ascii=False),flush=True)
        checkpoint=root/'phase1a_pilot_checkpoint.pt'
        torch.save({'task':'FR3_V2_PHASE1A_ACTIVE_PERCEPTION_PPO_V22',
            'policy_state_dict':actor.state_dict(),
            'optimizer_state_dict':trainer.optimizer.state_dict(),
            'collision_response_audited':False,
            'success_evaluation_performed':False,'scene_seed':int(args.seed),
            'training_success_proxy_only':True,'total_steps_this_seed':total_steps},checkpoint)
        result.update({'checkpoint':str(checkpoint),
            'rollout_summary':{'transitions':total_steps,
              'episode_termination_count':len(result['episodes']),
              'joint_target_ready':accepted,'hold_or_reject':holds,
              'actual_joint_motion_pair_count':physical_motion_samples,
              'physx_contact_sensor_positive_samples':physx_contact_samples,
              'ik_action_status_counts':reasons,
              'same_scene_episode_count':len(stack.report),
              'training_depth_nonzero_steps':train_depth_nonzero_steps,
              'training_proxy_success_count':train_proxy_successes,
              'max_true_depth_mm':None if train_depth_max_mm==-1e9 else train_depth_max_mm,
              'descent_gate_allowed_steps':descent_allowed_steps,
              'wrist_relative_valid_control_steps':wrist_relative_valid_steps,
              'wrist_fresh_control_steps':fresh_count,'raw_down_proposal_steps':raw_down,
              'nominal_downward_target_accepted_steps':executed_down,
              'max_visual_depth_mm':visual_depth_max,'motion_reason_counts':motion_reasons,
              'eval_actual_down_steps':actual_down_steps,'eval_inside_steps':actual_inside_steps,
              'eval_min_true_radial_mm':min_true_radial_mm,
              'no_precise_alignment_veto':True,
              'active_partial_cue_steps':partial_cue_steps,
              'active_coarse_valid_steps':coarse_valid_steps,
              'active_all_blind_steps':all_blind_steps,
              'total_reward':reward_sum},
            'status':'PHASE1A_STRICT_LEGAL_PPO_UPDATED_NOT_CERTIFIED'})
        print('[FR3_TRAIN_SEED_DONE] '+json.dumps(result['rollout_summary'],ensure_ascii=False),flush=True)
        return 0
    except Exception as exc:
        result['status']='ERROR'
        result['error']=f'{type(exc).__name__}:{exc}'
        result['traceback']=traceback.format_exc()
        print('[PHASE1A_STOP] '+result['error'],flush=True)
        return 2
    finally:
        if trace is not None:trace.close()
        if env is not None and hasattr(env.unwrapped,'_formal_stack'):
            result['private_scene_episode_records']=env.unwrapped._formal_stack.report
        # Strictly passive, bounded visual evidence. Never influences reward,
        # Actor/Critic, nominal IK, safety gating, or optimizer updates.
        if env is not None and hasattr(env.unwrapped,'_formal_stack'):
            try:
                stack=env.unwrapped._formal_stack
                evidence=stack._visual_evidence
                manifest=[];arrays={}
                for i,(meta,rgb,depth,K) in enumerate(evidence):
                    manifest.append({'index':i,**meta})
                    arrays[f'rgb_{i}']=rgb
                    arrays[f'depth_{i}']=depth
                    arrays[f'K_{i}']=K
                if arrays:
                    np.savez_compressed(root/'legal_wrist_rgbd_samples.npz',**arrays)
                (root/'legal_wrist_samples.json').write_text(
                    json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
                blind=stack._global_blind_evidence
                if blind is not None:
                    frames,meta=blind
                    arrays={}
                    for n,(rgb,depth,K) in frames.items():
                        arrays[n+'_rgb']=rgb
                        arrays[n+'_depth']=depth
                        arrays[n+'_K']=K
                    np.savez_compressed(root/'legal_global_blind_rgbd.npz',**arrays)
                    (root/'legal_global_blind_reason.json').write_text(
                        json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
                print('[FR3_VSD_EVIDENCE] '+json.dumps({
                    'count':len(manifest),'frame_data_only':True,
                    'passive_evidence_only':True},sort_keys=True),flush=True)
            except Exception as ev_exc:
                result['legal_visual_capture_error']=repr(ev_exc)
                print('[FR3_VSD_CAPTURE_STOP] '+repr(ev_exc),flush=True)
        try:
            run_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        except Exception as exc:print('[PHASE1A_REPORT_WRITE_FAILED] '+repr(exc),flush=True)
        try:
            if env is not None:env.close()
        finally:
            simulation_app.close()
        print('[PHASE1A_RESULT_FILE] '+str(run_path),flush=True)
