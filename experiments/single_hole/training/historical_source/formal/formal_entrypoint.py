"""Single Isaac Sim startup: multi-episode physical reset + legal PPO Stage0.

NO insertion success claim. No oracle controller, no privileged actor inputs.
Every random episode is physically audited prior to first PPO action/update.
"""
from __future__ import annotations
import json,traceback,time,hashlib,os
from pathlib import Path
import numpy as np
import torch

def run_formal(args,cfg_class,env_class,rgbd_rig,geom,mount_path,simulation_app):
    import gymnasium as gym
    import omni.usd
    from formal_runtime import FormalStack
    from ppo_core import ActorCritic,PPOTrainer
    run_path=Path(args.output)
    run_path.parent.mkdir(parents=True,exist_ok=True)
    result={'status':'ERROR','mode':'FORMAL_SINGLEHOLE_STAGE0_PPO',
       'stage0_no_contact_insertion_claim':True,'no_oracle_control':True,
       'PPO_actor_dim':42,'PPO_action_dim':5,'seed':int(args.seed),
       'episodes':[],'ppo_update':None,
       'stage0_training_not_final_insertion_rate':True}
    env=None
    try:
        name='FR3-V2-FormalRandomSingleHole-Stage0'
        gym.register(id=name,entry_point=f'__main__:{env_class.__name__}',disable_env_checker=True)
        cfg=cfg_class();cfg.scene.num_envs=1;cfg.seed=args.seed
        cfg.sim.device=args.device or 'cuda:0';cfg.sim.gravity=(0,0,-9.81)
        # 35s episode budget from second-version shell. Explicit 64-step
        # Stage0 rollouts never near implicit episode time limit.
        env=gym.make(name,cfg=cfg)
        u=env.unwrapped
        camera_keys=set(u.rgbd_cameras)
        if camera_keys!= {'top','oblique','wrist'}:
            raise RuntimeError('FORMAL_REQUIRED_CAMERA_MISSING_'+str(camera_keys))
        if u.wrist_camera_mount is None or u.wrist_camera_mount['preset']!='compact_up30':
            raise RuntimeError('FORMAL_WRIST_PRESET_NOT_APPROVED')
        u.configure_fixed_rgbd_views()
        stack=FormalStack(u,geom,{'stage':omni.usd.get_context().get_stage(),
             'ob_eye':rgbd_rig['oblique'][0], 'ob_target':rgbd_rig['oblique'][1],
             'mount_path':mount_path},args)
        u._formal_stack=stack
        torch.manual_seed(args.seed%2147483647)
        actor=ActorCritic().to(u.device)
        optimizer=PPOTrainer(actor)
        checkpoint_in=os.environ.get('FR3_STAGE0_CKPT_IN','').strip()
        if checkpoint_in:
            path=Path(checkpoint_in)
            if path != Path('/eno/formal/latest_stage0_ppo_checkpoint.pt') or not path.is_file():
                raise RuntimeError('CHECKPOINT_PATH_INVALID_OR_MISSING')
            saved=torch.load(path,map_location=u.device,weights_only=True)
            if saved.get('task')!='FR3_V2_STAGE0_PRECONTACT_RANDOM_SINGLEHOLE':
                raise RuntimeError('CHECKPOINT_TASK_MISMATCH')
            actor.load_state_dict(saved['policy_state_dict'],strict=True)
            optimizer.optimizer.load_state_dict(saved['optimizer_state_dict'])
            print('[FR3_FORMAL_CHECKPOINT_LOADED] '+str(path),flush=True)
        else:
            print('[FR3_FORMAL_INITIAL_POLICY] FRESH_SEEDED_PPO',flush=True)
        batches=[];results=[]
        # One geometry-authored random episode per PhysX process.  This avoids
        # invalidating articulation views by editing mounted colliders at reset.
        # The driver launches separate seeded processes and carries PPO weights.
        for episode in range(1):
            obs,info=env.reset(seed=args.seed+episode)
            if stack.index!=episode:raise RuntimeError('RESET_EPISODE_INDEX_MISMATCH')
            # Reset stabilization is NOT PPO data and never updates weights.
            for settle in range(8):
                action=torch.zeros((1,5),device=u.device)
                obs,r,terminated,truncated,info=env.step(action)
                if bool(terminated.any()) or bool(truncated.any()):
                    raise RuntimeError('FORMAL_SETTLE_UNEXPECTED_AUTO_RESET')
            proof=stack.audit_reset()
            print('[FR3_FORMAL_PRECONTACT_AUDIT] '+json.dumps({
                 'episode':episode,'seed':stack.reset_manager.private_spec.seed,
                 'usd_static_collision_authored':proof['usd_static_collision_authored'],
                 'oblique_error_m':proof['oblique_vs_private_hole_xy_error_m'],
                 'visual_synced':proof['visual_ok'],
                 'physical_collision_response_proven':False},ensure_ascii=False),flush=True)
            x=obs['policy'][0].detach().clone().float()
            episode_obs=[];episode_z=[];episode_lp=[];episode_v=[];episode_r=[];episode_done=[]
            status_counts={};first_rows=[];sum_rewards=0.
            for k in range(64):
                if not stack.reset_manager.allow_ppo_step():raise RuntimeError('PRECONTACT_SCENE_NOT_CONFIRMED')
                if tuple(x.shape)!=(42,) or not torch.isfinite(x).all():raise RuntimeError('PPO_ACTOR_OBS_INVALID')
                a,z,lp,val=actor.act(x.unsqueeze(0))
                next_obs,reward,terminated,truncated,info=env.step(a)
                if bool(terminated.any()) or bool(truncated.any()):
                    raise RuntimeError(f'FORMAL_UNEXPECTED_TERMINATION_EP{episode}_STEP{k}')
                decision=stack.last_decision
                status_counts[decision['status']]=status_counts.get(decision['status'],0)+1
                # Filter reward is allowed in the trainer ONLY, not actor input.
                reward_scalar=float(reward.reshape(-1)[0].detach().cpu())
                episode_obs.append(x.cpu().numpy());episode_z.append(z[0].cpu().numpy())
                episode_lp.append(float(lp[0].cpu()));episode_v.append(float(val[0].cpu()))
                episode_r.append(reward_scalar);episode_done.append(False)
                sum_rewards+=reward_scalar
                if k in (0,1,15,31,47,63):
                    first_rows.append({'policy_step':k+1,'observation_mask':list(stack.last_actor.masks),
                        'action5':a[0].cpu().numpy().tolist(),
                        'decision':decision,'joint_target':stack.last_q_target,
                        'reward':reward_scalar,'reward_reason':stack.last_reward.get('reason')})
                x=next_obs['policy'][0].detach().clone().float()
            # Each episode is a time-limited, nonterminal rollout; bootstrap
            # from the true last legal observation, not from next episode.
            with torch.no_grad():next_val=float(actor.critic(x.unsqueeze(0))[0,0].cpu())
            adv,ret=optimizer.gae(episode_r,episode_v,episode_done,last_value=next_val)
            batches.append((episode_obs,episode_z,episode_lp,ret,adv))
            results.append({'episode':episode,'private_seed':stack.reset_manager.private_spec.seed,
               'transitions':64,'sum_reward':sum_rewards,'action_statuses':status_counts,
               'trace_samples':first_rows,'PPO_rollout_in_PhysX':True,'contact_response_verified':False,
               'success_claim':False})
            print('[FR3_FORMAL_EPISODE] '+json.dumps({'episode':episode,
                'transitions':64,'reward_sum':sum_rewards,'action_statuses':status_counts,
                'preauthored_random_static_scene':True,'legal_visual_observation':True},ensure_ascii=False),flush=True)
        # PPO update only after this independent PhysX+vision reset proof and rollout.
        cat=lambda i:np.asarray([v for batch in batches for v in batch[i]])
        update=optimizer.update(cat(0),cat(1),cat(2),cat(3),cat(4))
        result['rollouts']=results
        result['ppo_update']=update
        ckpt=run_path.parent/'stage0_ppo_checkpoint.pt'
        torch.save({'policy_state_dict':actor.state_dict(),
                    'optimizer_state_dict':optimizer.optimizer.state_dict(),
                    'task':'FR3_V2_STAGE0_PRECONTACT_RANDOM_SINGLEHOLE',
                    'success_evaluation_performed':False},ckpt)
        result['checkpoint']=str(ckpt)
        result['status']='PASS_PRECONTACT_STATIC_RANDOM_SCENE_PPO_UPDATE_NO_CONTACT_CLAIM'
        print('[FR3_FORMAL_PPO_UPDATE] '+json.dumps(update,ensure_ascii=False),flush=True)
        return 0
    except Exception as exc:
        result['status']='ERROR'
        result['error']=f'{type(exc).__name__}: {exc}'
        result['traceback']=traceback.format_exc()
        print('[FR3_FORMAL_STOP] '+result['error'],flush=True)
        return 2
    finally:
        if env is not None:
            u=env.unwrapped
            if hasattr(u,'_formal_stack'):
                result['episodes']=u._formal_stack.report
        try:run_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        except Exception as exc:print('[FR3_FORMAL_SAVE_FAILED] '+repr(exc),flush=True)
        try:
            if env is not None:env.close()
        finally:simulation_app.close()
        print('[FR3_FORMAL_HOST_REPORT] '+str(run_path),flush=True)
