"""Isolated near-hole PPO training candidate; existing PPO trainer, IK and scene.
Preflight runs are diagnostic only, never demonstrations or PPO samples.
"""
from __future__ import annotations
import os,json,traceback,random,hashlib
from pathlib import Path
import numpy as np
import torch
from fresh_observation import OBS_DIM, SCHEMA, WRIST_VALID, MEMORY_VALID
from legal_training_reward import HORIZON
from private_geometry_feedback import geometry as private_geometry


TASK='FR3_V2_FRESH_STAGE1_20261201'
ARM='fresh'
MIN_BATCH=1024

def value(actor,x):
    if tuple(x.shape)!=(OBS_DIM,) or not torch.isfinite(x).all():raise RuntimeError('INVALID_ACTOR_OBS')
    with torch.no_grad():return float(actor.critic(x.reshape(1,OBS_DIM))[0,0].cpu().item())

def rng_state():
    n=np.random.get_state()
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'python':random.getstate(),'numpy':(n[0],n[1].tolist(),n[2],n[3],n[4])}

def restore_rng(s):
    torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])
    random.setstate(s['python']); n=s['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))

def checkpoint(actor,trainer,progress,seed,folder):
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/f'step_{progress:09d}.pt';tmp=p.with_suffix('.tmp')
    if p.exists():raise RuntimeError('CHECKPOINT_EXISTS')
    torch.save({'task':TASK,'observation_schema':SCHEMA,'global_steps':progress,'scene_seed':seed,
        'policy_state_dict':actor.state_dict(),'optimizer_state_dict':trainer.optimizer.state_dict(),
        'rng':rng_state(),'physical_insertion_success_certified':False},tmp)
    # Commit only a completed optimizer update, never a partial rollout.
    with tmp.open('rb') as fh:os.fsync(fh.fileno())
    os.replace(tmp,p)
    fd=os.open(folder,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    # Keep every committed checkpoint; never delete historical weights.
    return str(p)

def deterministic_action(actor,x):
    from unittest.mock import patch
    from torch.distributions import Normal
    def at_mean(dist,sample_shape=torch.Size()):return dist.loc.expand(torch.Size(sample_shape)+dist.loc.shape)
    with torch.no_grad():
        inp=x.reshape(1,OBS_DIM); mu=actor.actor(inp)
        with patch.object(Normal,'sample',at_mean),patch.object(Normal,'rsample',at_mean):a,z,*_=actor.act(inp)
        if tuple(a.shape)!=(1,5) or not torch.allclose(z,mu,atol=1e-5,rtol=1e-5) or not torch.isfinite(a).all() or torch.any(torch.abs(a)>1.00001):raise RuntimeError('EVAL_DETERMINISTIC_ACTION_INVALID')
        return a

def run_phase1a(args,cfg_class,env_class,rgbd_rig,geom,mount_path,simulation_app):
    import gymnasium as gym
    import omni.usd
    from phase1a_runtime import FormalStack
    from phase1a_gae import compute_gae
    from ppo_core import ActorCritic,PPOTrainer
    import inspect
    if not inspect.getfile(PPOTrainer).startswith('/eno/train/src/'):
        raise RuntimeError('PPO58_OVERLAY_NOT_LOADED')
    from flange_phase1a_contract import validate_flange_for_phase1a
    from evaluation_sidecar import collect_private_evidence
    from nominal_fr3_kinematics import quat_rot
    root=Path(args.output).parent;root.mkdir(parents=True,exist_ok=True)
    mode=os.environ.get('FR3_MODE','train'); start=int(os.environ.get('FR3_START','0')); count=int(os.environ.get('FR3_COUNT','0'))
    result={'task':TASK,'mode':mode,'seed':int(args.seed),'status':'ERROR','global_start':start,'completed_steps':0,'updates':[],
            'physical_success_certified':False,'diagnostic_only':mode.startswith('preflight'),'private_reset_and_scalar_reward_only':True,
            'observation_schema':SCHEMA,'static_geometry_per_process':True,'nearhole_only_not_full_task':True}
    fixed_home=os.environ.get('FR3_COURSE')=='fixed_home'
    result.update(stage2_mixed_course=True,truth_used_by_reset=not fixed_home,nearhole_only_not_full_task=not fixed_home)
    result.update(diagnostic_only=True,policy_rollout_steps=0,training_updates=0,private_reset_and_scalar_reward_only=False,diagnostic_private_geometry_stop=True)
    env=None;trace=None
    try:
        variant=os.environ.get('FR3_ABLATION_VARIANT')
        if mode != 'eval' or os.environ.get('FR3_COURSE') not in ('fixed_home','mixed58') or count!=0 or start!=100734 or variant not in ('E',):raise ValueError('ABLATION_EVAL_ONLY')
        result['ablation_variant']=variant
        import legal_training_reward
        result['stage2_overlay_sha256']={'phase1a_entrypoint.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'legal_training_reward.py':hashlib.sha256(Path(inspect.getfile(legal_training_reward)).read_bytes()).hexdigest()}
        import nominal_wrist_axis_prior, phase1a_runtime, formal_core, phase1a_gae, nominal_ik_bridge, action_contract, fresh_observation, fresh_reward, ppo_core, nominal_fr3_kinematics
        mods=(nominal_wrist_axis_prior,phase1a_runtime,formal_core,phase1a_gae,nominal_ik_bridge,action_contract,fresh_observation,fresh_reward,ppo_core,nominal_fr3_kinematics)
        loaded={m.__name__:{'path':inspect.getfile(m),'sha256':hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()} for m in mods}
        result['stage2_overlay_sha256']['phase1a_runtime.py']=loaded['phase1a_runtime']['sha256']
        import robust_geometry
        result['stage2_overlay_sha256']['robust_geometry.py']=hashlib.sha256(Path(inspect.getfile(robust_geometry)).read_bytes()).hexdigest()
        if not inspect.getfile(robust_geometry).startswith('/eno/train/src/'):raise RuntimeError('ROBUST_GEOMETRY_IMPORT_DRIFT')
        (root/'loaded_modules.json').write_text(json.dumps(loaded,indent=2))
        if loaded['nominal_wrist_axis_prior']['sha256']!='678cc4dffd360197519273b2df414d84555fdce1d3e1065049ef3241249ea06f':raise RuntimeError('WRIST_PRIOR_SOURCE_DRIFT')
        if any(not v['path'].startswith('/eno/train/src/') for k,v in loaded.items() if k!='nominal_wrist_axis_prior'):raise RuntimeError('OVERLAY_IMPORT_DRIFT')
        from capture_depth import check_nominal_geometry
        check_nominal_geometry(geom, root)
        if mode=='train' and (count<MIN_BATCH or start<0):raise ValueError('INVALID_TRAIN_BUDGET')
        if mode in ('train','collect','eval'):
            # Host runner pins immutable source and validates both preflight reports.
            for name in ('preflight_positive','preflight_negative'):
                report=json.loads(Path('/eno/train/output/'+name+'/report.json').read_text())
                if report.get('status')!='PREFLIGHT_COMPLETE' or report.get('mode')!=name or report.get('task')!=TASK or report.get('observation_schema')!=SCHEMA:raise RuntimeError('PREFLIGHT_REQUIRED:'+name)
        result['loaded_ppo_core_sha256']=hashlib.sha256(Path(inspect.getfile(PPOTrainer)).read_bytes()).hexdigest()
        cfg=cfg_class();cfg.scene.num_envs=1;cfg.seed=int(args.seed);cfg.sim.device=args.device or 'cuda:0';cfg.sim.gravity=(0,0,-9.81);cfg.observation_space=OBS_DIM
        if hasattr(cfg,'episode_length_s'):
            cfg.episode_length_s=max(float(cfg.episode_length_s),(HORIZON+100)*float(cfg.sim.dt)*int(cfg.decimation))
        result['horizon']=HORIZON
        gym.register(id='FR3-V2-NearHoleGeometry',entry_point=f'__main__:{env_class.__name__}',disable_env_checker=True)
        import single_physics_probe as physics_probe
        with physics_probe.scene_override(geom):
            env=gym.make('FR3-V2-NearHoleGeometry',cfg=cfg);u=env.unwrapped
        result['flange_7dof_startup_proof']=validate_flange_for_phase1a(u)
        if set(u.rgbd_cameras)!={'top','oblique','wrist'} or u.peg_contact_sensor is None or u.wrist_camera_mount['preset']!='compact_up20':raise RuntimeError('INVALID_SENSOR_CONFIG')
        u.configure_fixed_rgbd_views()
        stack=FormalStack(u,geom,{'stage':omni.usd.get_context().get_stage(),'ob_eye':rgbd_rig['oblique'][0],'ob_target':rgbd_rig['oblique'][1],'top_eye':rgbd_rig['top'][0],'top_target':rgbd_rig['top'][1],'mount_path':mount_path},args);u._formal_stack=stack
        def settle():
            stable=0
            for _ in range(100):
                ob,_,t,tr,_=env.step(torch.zeros((1,5),device=u.device));q,dq,why,lag=stack.legal_encoder_safety()
                if why or bool(t.any()) or bool(tr.any()):raise RuntimeError('RESET_SETTLE_UNSAFE:'+str(why))
                stable=stable+1 if lag<=.008 and np.max(np.abs(dq))<=.04 else 0
                if stable>=8:break
            if stable<8:raise RuntimeError('RESET_SETTLE_UNSTABLE')
            proof=stack.audit_reset(); x=ob['policy'][0].detach().clone().float()
            if tuple(x.shape)!=(OBS_DIM,) or not torch.isfinite(x).all():raise RuntimeError('RESET_OBSERVATION_INVALID')
            # Verify sampled initial pose only; not a deployed stage switch.
            ev=collect_private_evidence(u,stack.end_id);g=ev['geometry_private'];force=u.sample_peg_contact_forces()
            # Audit actual settled initial pose; never adjust an online policy action.
            # The small extra envelope accommodates reset IK and physics settling.
            if fixed_home:
                from legal_training_reward import FIXED_HOME_Q7
                if not np.allclose(u._phase1_curriculum_q.detach().cpu().numpy(),FIXED_HOME_Q7,atol=1e-6,rtol=0):
                    raise RuntimeError('FIXED_HOME_TARGET_MISMATCH')
                if np.max(np.abs(q-np.asarray(FIXED_HOME_Q7)))>.008:
                    raise RuntimeError('FIXED_HOME_ENCODER_MISMATCH')
                reset_ok=True
            elif mode.startswith('preflight'):
                reset_ok=(0<=float(g['radial_m'])<=.007 and -.028<=float(g['depth_m'])<0)
            elif os.environ.get('FR3_COURSE')=='retention':
                reset_ok=(0<=float(g['radial_m'])<=.00050 and -.0053<=float(g['depth_m'])<=-.0027 and abs(float(g['tilt_deg']))<=.30)
            elif os.environ.get('FR3_COURSE')=='mixed58':
                reset_ok=(0<=float(g['radial_m'])<=.00330 and -.0083<=float(g['depth_m'])<=-.0047 and abs(float(g['tilt_deg']))<=.50)
            else:
                reset_ok=(0<=float(g['radial_m'])<=.00120 and -.0083<=float(g['depth_m'])<=-.0047 and abs(float(g['tilt_deg']))<=.50)
            if not reset_ok:raise RuntimeError('STAGE2A_RESET_GEOMETRY_INVALID:'+str(g))
            # Reset-only scalar baseline: no private value enters observation or action.
            axis=quat_rot(u.robot.data.body_quat_w[0,stack.end_id].detach().cpu().numpy())@np.asarray(u.axis_link_local,float)
            pg=private_geometry(ev['tip_world_private_m'],axis,ev['hole_world_private_m'])
            stack.shallow_shaper.prime(pg['depth_m'],pg['entry_radial_m'],pg['tilt_rad']);stack.prev_private_tilt=pg['tilt_rad']
            if not force.get('sample_is_valid') or force.get('net_force_N',0)>.2 or force.get('wall_force_N',0)>.2:raise RuntimeError('RESET_CONTACT_INVALID')
            reset_diag={'episode':stack.index,'geometry_private_reset_only':g,'new_visual_valid':bool(x[WRIST_VALID]>.5),'legal_obs30':x.cpu().tolist(),'private_rotation_scoring_only_B':np.cross(axis/np.linalg.norm(axis),np.array([0.,0.,-1.])).tolist()}
            result.setdefault('settled_reset_diagnostics',[]).append(reset_diag)
            if stack.index<4:
                cam=u.rgbd_cameras['wrist']
                np.savez_compressed(root/f'wrist_reset_{stack.index:03d}_rgbd.npz',rgb=cam.data.output['rgb'][0].detach().cpu().numpy(),depth=cam.data.output['distance_to_image_plane'][0].detach().cpu().numpy(),K=cam.data.intrinsic_matrices[0].detach().cpu().numpy(),q7=u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy())
            print('[FR3_NEARHOLE_RESET_READY] '+json.dumps(reset_diag,default=str),flush=True)
            return x
        env.reset(seed=int(args.seed));x=settle()
        stack.report[-1]['policy_rollout_started']=False
        stack.report[-1]['diagnostic_control_ready']=True
        result['physics_probe']=physics_probe.run_probe(u,stack,geom,root)
        result['status']='PHYSICS_PROBE_COMPLETE'
        return 0
    except Exception as exc:
        result.update(error=repr(exc),traceback=traceback.format_exc());print('[FR3_TRAIN_STOP] '+repr(exc),flush=True);return 2
    finally:
        if trace is not None:trace.close()
        if env is not None and hasattr(env.unwrapped,'_formal_stack'):result['reset_records']=env.unwrapped._formal_stack.report
        Path(args.output).write_text(json.dumps(result,indent=2,default=str))
        try:
            if env is not None:env.close()
        finally:simulation_app.close()
