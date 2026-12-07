"""FR3 inference: final E inference implementation."""
from __future__ import annotations

# Phase1A Entrypoint
import os,json,traceback,random,hashlib
from pathlib import Path
import numpy as np
import torch
from fr3_insert.observation import OBS_DIM
from fr3_insert.observation import SCHEMA
from fr3_insert.observation import WRIST_VALID
from fr3_insert.observation import MEMORY_VALID
from fr3_insert.metrics import HORIZON
from fr3_insert.metrics import geometry as private_geometry


TASK='FR3_V2_FRESH_STAGE1_20261201'


def run_inference(args,cfg_class,env_class,rgbd_rig,geom,mount_path,simulation_app):
    import gymnasium as gym
    import omni.usd
    from fr3_insert.runtime import InsertionRuntime
    from fr3_insert.policy import ActorCritic
    from fr3_insert.policy import deterministic_action
    import inspect
    from fr3_insert.scene_validation import validate_flange_for_phase1a
    from fr3_insert.metrics import collect_private_evidence
    from fr3_insert.kinematics import quat_rot
    root=Path(args.output).parent;root.mkdir(parents=True,exist_ok=True)
    mode=os.environ.get('FR3_MODE','train'); start=int(os.environ.get('FR3_START','0')); count=int(os.environ.get('FR3_COUNT','0'))
    result={'task':TASK,'mode':mode,'seed':int(args.seed),'status':'ERROR','global_start':start,'completed_steps':0,'updates':[],
            'physical_success_certified':False,'refactored_candidate':True,'diagnostic_only':mode.startswith('preflight'),'private_reset_and_scalar_reward_only':True,
            'observation_schema':SCHEMA,'static_geometry_per_process':True,'nearhole_only_not_full_task':True}
    fixed_home=os.environ.get('FR3_COURSE')=='fixed_home'
    result.update(stage2_mixed_course=True,truth_used_by_reset=not fixed_home,nearhole_only_not_full_task=not fixed_home)
    env=None;trace=None
    try:
        variant=os.environ.get('FR3_ABLATION_VARIANT')
        if mode != 'eval' or os.environ.get('FR3_COURSE') != 'fixed_home' or count!=0 or start!=100734 or variant not in ('E',):raise ValueError('ABLATION_EVAL_ONLY')
        result['ablation_variant']=variant
        # The refactored source has its own identity; never report old hashes as new.
        from fr3_insert.sensor_io import check_nominal_geometry
        from fr3_insert.provenance import runtime_source_identity
        loaded=runtime_source_identity()
        result['refactored_module_sha256']={k:v['sha256'] for k,v in loaded.items()}
        (root/'loaded_modules.json').write_text(json.dumps(loaded,indent=2))
        check_nominal_geometry(geom, root)
        # Compact attestation of the original preflight prerequisites. The raw
        # reports are archived; this is not a new physical certification.
        attest=json.loads(Path('/fr3/single_hole/configs/preflight_attestations.json').read_text())
        for name in ('preflight_positive','preflight_negative'):
            report=attest[name]
            if report.get('status')!='PREFLIGHT_COMPLETE' or report.get('mode')!=name or report.get('task')!=TASK or report.get('observation_schema')!=SCHEMA:
                raise RuntimeError('PREFLIGHT_REQUIRED:'+name)
        cfg=cfg_class();cfg.scene.num_envs=1;cfg.seed=int(args.seed);cfg.sim.device=args.device or 'cuda:0';cfg.sim.gravity=(0,0,-9.81);cfg.observation_space=OBS_DIM
        if hasattr(cfg,'episode_length_s'):
            cfg.episode_length_s=max(float(cfg.episode_length_s),(HORIZON+100)*float(cfg.sim.dt)*int(cfg.decimation))
        result['horizon']=HORIZON
        gym.register(id='FR3-V2-NearHoleGeometry',entry_point=f'__main__:{env_class.__name__}',disable_env_checker=True)
        env=gym.make('FR3-V2-NearHoleGeometry',cfg=cfg);u=env.unwrapped
        result['flange_7dof_startup_proof']=validate_flange_for_phase1a(u)
        if set(u.rgbd_cameras)!={'top','oblique','wrist'} or u.peg_contact_sensor is None or u.wrist_camera_mount['preset']!='compact_up20':raise RuntimeError('INVALID_SENSOR_CONFIG')
        u.configure_fixed_rgbd_views()
        stack=InsertionRuntime(u,geom,{'stage':omni.usd.get_context().get_stage(),'ob_eye':rgbd_rig['oblique'][0],'ob_target':rgbd_rig['oblique'][1],'top_eye':rgbd_rig['top'][0],'top_target':rgbd_rig['top'][1],'mount_path':mount_path},args);u._formal_stack=stack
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
            from fr3_insert.metrics import FIXED_HOME_Q7
            if not np.allclose(u._phase1_curriculum_q.detach().cpu().numpy(),FIXED_HOME_Q7,atol=1e-6,rtol=0):
                raise RuntimeError('FIXED_HOME_TARGET_MISMATCH')
            if np.max(np.abs(q-np.asarray(FIXED_HOME_Q7)))>.008:
                raise RuntimeError('FIXED_HOME_ENCODER_MISMATCH')
            reset_ok=True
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
        trace=(root/'transition_private.jsonl').open('x',encoding='utf8')
        rng_seed=2026120101;torch.manual_seed(rng_seed);np.random.seed(rng_seed);random.seed(rng_seed)
        actor=ActorCritic(obs_dim=OBS_DIM).to(u.device)
        ckpath=os.environ['FR3_CHECKPOINT']
        ck=torch.load(ckpath,map_location='cpu',weights_only=True)
        digest=hashlib.sha256(Path(ckpath).read_bytes()).hexdigest()
        if not (ck.get('task')==TASK and ck.get('global_steps')==start and ck.get('observation_schema')==SCHEMA):
            raise RuntimeError('CHECKPOINT_CONTRACT_MISMATCH')
        actor.load_state_dict(ck['policy_state_dict'],strict=True)
        result.update(loaded_checkpoint_sha256=digest,parent_import=False,course='fixed_home')
        from fr3_insert.runtime import approach_ablation
        if mode=='eval':
            actor.eval(); episodes=[]
            n_eval=int(os.environ.get('FR3_EVAL_EPISODES','1'))
            if n_eval!=1:raise RuntimeError('BAD_EVAL_COUNT')
            for ep in range(n_eval):
                max_depth=-1.;max_wall=0.;min_rad=1.;unsafe=False
                initial={'depth_m':stack.shallow_shaper.prev_depth,'entry_radial_m':stack.shallow_shaper.prev_radial,'tilt_rad':stack.shallow_shaper.prev_tilt}
                first_entry=None; z_nonnegative=0; z_count=0
                for j in range(HORIZON):
                    # Preserve base observation for reward, perception and reset; modify only Actor input in B.
                    if not np.allclose(x.cpu().numpy(),stack.last_policy_obs,atol=1e-7,rtol=0):raise RuntimeError('ABLATION_OBSERVATION_TIMING_DRIFT')
                    ax,spec=approach_ablation(x.cpu().numpy(),bool(stack.last_absolute_obs54[40]>.5),variant)
                    stack.eval_approach_spec=spec
                    policy_x=torch.as_tensor(ax,device=x.device,dtype=x.dtype)
                    a=deterministic_action(actor,policy_x)
                    ob,r,t,tr,_=env.step(a); row=stack.last_phase1_step
                    g=row['private_joint_geometry'];f=row['contact_sensor_training_terminal_only']
                    max_depth=max(max_depth,g['depth_m']);min_rad=min(min_rad,g['entry_radial_m']);max_wall=max(max_wall,float(f['wall_force_N']));unsafe|=bool(row['safety'])
                    z_nonnegative+=int(float(a[0,2].item())>=0);z_count+=1
                    if first_entry is None and g['depth_m']>=0:first_entry=dict(g)
                    trace.write(json.dumps({'eval_episode':ep,'step':j,'actor_obs30':policy_x.cpu().tolist(),'base_actor_obs30':x.cpu().tolist(),'approach_ablation':spec,'ppo_raw_action5':a[0].cpu().tolist(),**row},default=str)+'\n')
                    if bool(t.any()) or bool(tr.any()):break
                    x=ob['policy'][0].detach().clone().float()
                if not (bool(t.any()) or bool(tr.any())):raise RuntimeError('EVAL_HORIZON_NOT_TERMINATED')
                episodes.append({'episode':ep,'steps':j+1,'candidate_success':bool(row['train_proxy']['success_candidate']),'reason':row['reason'],'last_private_geometry':row['private_joint_geometry'],'max_depth_m':max_depth,'min_entry_radial_m':min_rad,'max_wall_force_N':max_wall,'unsafe':unsafe,'initial_private_geometry':initial,'first_entry_private_geometry':first_entry,'nonnegative_z_steps':z_nonnegative,'z_action_count':z_count})
                if ep<n_eval-1:x=settle()
            trace.flush();os.fsync(trace.fileno())
            result['episodes']=episodes;result['fixed_level']=int(os.environ['FR3_FIXED_LEVEL']);result['status']='FROZEN_EVAL_COMPLETE';return 0
        raise RuntimeError('INFERENCE_ONLY')
    except Exception as exc:
        result.update(error=repr(exc),traceback=traceback.format_exc());print('[FR3_TRAIN_STOP] '+repr(exc),flush=True);return 2
    finally:
        if trace is not None:trace.close()
        if env is not None and hasattr(env.unwrapped,'_formal_stack'):result['reset_records']=env.unwrapped._formal_stack.report
        Path(args.output).write_text(json.dumps(result,indent=2,default=str))
        try:
            if env is not None:env.close()
        finally:simulation_app.close()
