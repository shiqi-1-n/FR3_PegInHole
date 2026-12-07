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



# Visualization only: read already rendered RGB, never set any simulation state.
def demo_frame(u,folder,index):
    import struct,zlib
    def rgb(name):
        a=u.rgbd_cameras[name].data.output['rgb'][0].detach().cpu().numpy()
        if a.ndim!=3 or a.shape[2]<3:raise RuntimeError('DEMO_RGB_SHAPE '+name)
        a=a[:,:,:3]
        if np.issubdtype(a.dtype,np.floating):
            if np.max(a)<=1.0001:a=a*255
        return np.clip(a,0,255).astype(np.uint8)
    def tile(a,w,h):
        oh,ow=a.shape[:2]; s=min(w/ow,h/oh); nw=max(1,round(ow*s)); nh=max(1,round(oh*s))
        rr=np.minimum((np.arange(nh)*oh/nh).astype(int),oh-1); cc=np.minimum((np.arange(nw)*ow/nw).astype(int),ow-1)
        out=np.zeros((h,w,3),dtype=np.uint8); y=(h-nh)//2; x=(w-nw)//2
        out[y:y+nh,x:x+nw]=a[rr[:,None],cc[None,:]]; return out
    canvas=np.concatenate((tile(rgb('oblique'),640,480),np.concatenate((tile(rgb('top'),320,240),tile(rgb('wrist'),320,240)),axis=0)),axis=1)
    def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    h,w=canvas.shape[:2]; scan=b''.join(b'\x00'+r.tobytes() for r in canvas)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(scan,1))+chunk(b'IEND',b'')
    (folder/f'frame_{index:06d}.png').write_bytes(png)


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
        trace=(root/'transition_private.jsonl').open('x',encoding='utf8')
        if mode.startswith('preflight'):
            # Privileged positive/negative diagnostic, no Actor/Trainer creation.
            # Fixed Z descent. In positive only, use the private scorer to stop and hold at target.
            maxdepth=-1.;wall=0.;ok=False; lastdepth=-1.
            for j in range(HORIZON):
                a=torch.tensor([[0.,0.,0. if mode=='preflight_positive' and lastdepth>=.020 else -1.,0.,0.]],device=u.device)
                _,_,t,tr,_=env.step(a);r=stack.last_phase1_step; g=r['private_joint_geometry']; f=r['contact_sensor_training_terminal_only']
                lastdepth=g['depth_m'];maxdepth=max(maxdepth,lastdepth);wall=max(wall,float(f['wall_force_N']))
                trace.write(json.dumps({'step':j,**r},default=str)+'\n');trace.flush()
                if mode=='preflight_positive' and r['train_proxy']['success_candidate'] and not r['safety']:
                    ok=True;break
                if mode=='preflight_negative' and wall>.2 and maxdepth<.020 and not r['train_proxy']['success_candidate']:
                    ok=True;break
                if bool(t.any()) or bool(tr.any()):break
                if mode=='preflight_negative' and maxdepth>=.020:break
            result.update(max_depth_m=maxdepth,max_wall_force_N=wall,last_step=r,preflight_steps=j+1)
            if not ok:raise RuntimeError('DEPTH_OR_CONTACT_PREFLIGHT_NOT_PASSED')
            result['status']='PREFLIGHT_COMPLETE';print('[FR3_PREFLIGHT_COMPLETE] '+mode,flush=True);return 0
        rng_seed=2026120101;torch.manual_seed(rng_seed);np.random.seed(rng_seed);random.seed(rng_seed)
        actor=ActorCritic(obs_dim=OBS_DIM).to(u.device);trainer=PPOTrainer(actor) if mode=='train' else None
        if start==0 and mode=='train':
            with torch.no_grad(): actor.actor[-1].weight.mul_(.01);actor.actor[-1].bias.zero_()
        ckpath=os.environ.get('FR3_CHECKPOINT','')
        if ckpath:
            ck=torch.load(ckpath,map_location='cpu',weights_only=True)
            digest=hashlib.sha256(Path(ckpath).read_bytes()).hexdigest()
            own=(ck.get('task')==TASK and ck.get('global_steps')==start and start>0)
            if not (own and ck.get('observation_schema')==SCHEMA):raise RuntimeError('CHECKPOINT_CONTRACT_MISMATCH')
            actor.load_state_dict(ck['policy_state_dict'],strict=True)
            if trainer is not None and own:
                trainer.optimizer.load_state_dict(ck['optimizer_state_dict']);restore_rng(ck['rng'])
            result.update(loaded_checkpoint_sha256=digest,parent_import=False,course=os.environ.get('FR3_COURSE','stage2a'))
        else:
            if not (ARM=='fresh' and mode=='train' and start==0):raise RuntimeError('CHECKPOINT_REQUIRED')
            result.update(parent_import=False,course=os.environ.get('FR3_COURSE','stage2a'),initialization='fresh_actor_critic')
            print('[FR3_OBS_FRESH_START]',flush=True)
        if mode=='collect':
            # Frozen on-policy sampling; independent RNG per physical scene.
            # No optimizer constructed, no privileged state in the exported buffer.
            seed=int(os.environ['FR3_SAMPLE_SEED']); torch.manual_seed(seed)
            np.random.seed(seed % (2**32)); random.seed(seed)
            actor.eval(); xs=[]; zs=[]; lps=[]; vs=[]; ns=[]; rs=[]; ts=[]; trs=[]
            max_depth=-1.; min_rad=1.; max_wall=0.; wrist_valid=memory_valid=0; z_sum=0.
            for j in range(HORIZON):
                if not stack.ready:raise RuntimeError('PPO_BEFORE_RESET_AUDIT')
                with torch.no_grad():
                    mean=deterministic_action(actor,x)[0].cpu().tolist()
                    a,z,lp,v=actor.act(x.unsqueeze(0))
                ob,r,t,tr,_=env.step(a);t=bool(t.item());tr=bool(tr.item());row=stack.last_phase1_step
                if (t and tr) or t!=bool(row['terminated']) or tr!=bool(row['truncated']):raise RuntimeError('TERMINAL_MDP_MISMATCH')
                final=stack.final_observation_before_autoreset if (t or tr) else ob['policy']
                if final is None or tuple(final.shape)!=(1,OBS_DIM):raise RuntimeError('FINAL_OBSERVATION_INVALID')
                g=row['private_joint_geometry'];f=row['contact_sensor_training_terminal_only']
                max_depth=max(max_depth,g['depth_m']);min_rad=min(min_rad,g['entry_radial_m']);max_wall=max(max_wall,float(f['wall_force_N']));wrist_valid+=int(x[WRIST_VALID].item()>.5);memory_valid+=int(x[MEMORY_VALID].item()>.5);z_sum+=float(a[0,2].item())
                xs.append(x.detach().cpu().numpy().copy());zs.append(z[0].cpu().numpy().copy());lps.append(float(lp[0].cpu()));vs.append(float(v[0].cpu()));ns.append(value(actor,final[0]));rs.append(float(r.item()));ts.append(t);trs.append(tr)
                trace.write(json.dumps({'parent_global_steps':start,'local_step':j,'actor_obs30':xs[-1].tolist(),'ppo_raw_action5':a[0].cpu().tolist(),'ppo_mean_action5':mean,'ppo_latent_z5':zs[-1].tolist(),'old_logp':lps[-1],'value_t':vs[-1],'value_tp1':ns[-1],**row},default=str)+'\n')
                if t or tr:break
                x=ob['policy'][0].detach().clone().float()
            if not (ts[-1] or trs[-1]):raise RuntimeError('COLLECT_HORIZON_NOT_TERMINATED')
            buf=dict(obs=np.asarray(xs,np.float32),z=np.asarray(zs,np.float32),old_logp=np.asarray(lps,np.float32),value=np.asarray(vs,np.float32),next_value=np.asarray(ns,np.float32),reward=np.asarray(rs,np.float32),terminated=np.asarray(ts,bool),truncated=np.asarray(trs,bool))
            if not all(np.isfinite(v).all() for v in buf.values()):raise RuntimeError('BUFFER_NONFINITE')
            trace.flush();os.fsync(trace.fileno())
            with (root/'rollout.npz.tmp').open('xb') as fh:
                np.savez_compressed(fh,**buf);fh.flush();os.fsync(fh.fileno())
            os.replace(root/'rollout.npz.tmp',root/'rollout.npz')
            result.update(status='FROZEN_COLLECT_COMPLETE',completed_steps=len(xs),sample_seed=seed,fixed_level=int(os.environ['FR3_FIXED_LEVEL']),rollout_sha256=hashlib.sha256((root/'rollout.npz').read_bytes()).hexdigest(),candidate_success=bool(row['train_proxy']['success_candidate']),unsafe=bool(row['safety']),reason=row['reason'])
            result.update(max_depth_mm=max_depth*1000,min_entry_radial_mm=min_rad*1000,max_wall_force_N=max_wall,wrist_valid_steps=wrist_valid,memory_valid_steps=memory_valid,mean_z_action=z_sum/len(xs),mean_reward=float(np.mean(rs)))
            print('[FR3_FROZEN_COLLECT_COMPLETE] '+str(len(xs)),flush=True);return 0
        if mode=='eval':
            actor.eval(); episodes=[]
            demo_dir=root/'frames'; demo_dir.mkdir(exist_ok=False)
            demo_stride=3; demo_count=0; demo_error=None
            demo_dt=float(cfg.sim.dt)*int(cfg.decimation)
            (root/'video_meta.json').write_text(json.dumps({'stride':demo_stride,'policy_dt_s':demo_dt,'fps':1/(demo_stride*demo_dt),'layout':'left oblique; upper right top; lower right wrist','capture':'pre-action; terminal autoreset not captured'}))
            n_eval=int(os.environ.get('FR3_EVAL_EPISODES','3'))
            if not 1<=n_eval<=10:raise RuntimeError('BAD_EVAL_COUNT')
            for ep in range(n_eval):
                max_depth=-1.;max_wall=0.;min_rad=1.;unsafe=False
                initial={'depth_m':stack.shallow_shaper.prev_depth,'entry_radial_m':stack.shallow_shaper.prev_radial,'tilt_rad':stack.shallow_shaper.prev_tilt}
                first_entry=None; z_nonnegative=0; z_count=0
                for j in range(HORIZON):
                    if j%demo_stride==0 and demo_error is None:
                        try:
                            demo_frame(u,demo_dir,demo_count); demo_count+=1
                        except Exception as exc:
                            demo_error=repr(exc); print('[FR3_DEMO_CAPTURE_ERROR] '+demo_error,flush=True)
                    # Preserve base observation for reward, perception and reset; modify only Actor input in B.
                    if not np.allclose(x.cpu().numpy(),stack.last_policy_obs,atol=1e-7,rtol=0):raise RuntimeError('ABLATION_OBSERVATION_TIMING_DRIFT')
                    ax,spec=phase1a_runtime.approach_ablation(x.cpu().numpy(),bool(stack.last_absolute_obs54[40]>.5),variant)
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
            result['demo_capture']={'frames':demo_count,'error':demo_error};
            result['episodes']=episodes;result['fixed_level']=int(os.environ['FR3_FIXED_LEVEL']);result['status']='FROZEN_EVAL_COMPLETE';return 0
        # Audit actual external trainer configuration; no host torch.
        gamma=float(trainer.cfg.gamma);lam=float(trainer.cfg.gae_lambda)
        if not (0<gamma<=1 and 0<=lam<=1):raise RuntimeError('INVALID_PPO_DISCOUNT_CONFIG')
        a_test,r_test=compute_gae([1.,2.],[0.,0.],[0.,99.],[False,True],[False,False],gamma=gamma,gae_lambda=lam)
        if not np.allclose(np.asarray(a_test),[1+gamma*lam*2,2],atol=1e-5) or not np.allclose(np.asarray(r_test),[1+gamma*lam*2,2],atol=1e-5):raise RuntimeError('PPO_GAE_TERMINAL_AUDIT_FAILED')
        result['ppo_config']={'gamma':gamma,'gae_lambda':lam,'rollout_minimum':MIN_BATCH,'complete_episode_batch':True,'task_horizon':HORIZON,'timeout_is_task_terminal':True}
        print('[FR3_PPO_CONFIG] '+json.dumps(result['ppo_config']),flush=True)
        # All on-policy actions and updates use the original PPO implementation.
        progress=start
        while progress-start<count:
            old_obs=[];old_z=[];old_lp=[];values=[];next_values=[];rewards=[];terms=[];truncs=[]
            valid=contacts=successes=unsafe=accepted=memory_valid=memory_only=0;maxdepth=-1.;minrad=1.
            k=0
            while k<MIN_BATCH or not (terms[-1] or truncs[-1]):
                if not stack.ready:raise RuntimeError('PPO_BEFORE_RESET_AUDIT')
                with torch.no_grad():
                    mean_action=deterministic_action(actor,x)[0].cpu().tolist()
                    a,z,lp,v=actor.act(x.unsqueeze(0))
                ob,r,t,tr,_=env.step(a);t=bool(t.item());tr=bool(tr.item());row=stack.last_phase1_step
                if t and tr or t!=bool(row['terminated']) or tr!=bool(row['truncated']):raise RuntimeError('TERMINAL_MDP_MISMATCH')
                final=stack.final_observation_before_autoreset if (t or tr) else ob['policy']
                if final is None or tuple(final.shape)!=(1,OBS_DIM):raise RuntimeError('FINAL_OBSERVATION_INVALID')
                memory_valid+=int(x[MEMORY_VALID].item()>.5);memory_only+=int(x[MEMORY_VALID].item()>.5 and x[WRIST_VALID].item()<=.5)
                old_obs.append(x.detach().cpu().numpy().copy());old_z.append(z[0].detach().cpu().numpy().copy());old_lp.append(float(lp[0].cpu()));values.append(float(v[0].cpu()));next_values.append(value(actor,final[0]))
                rr=float(r.item());rewards.append(rr);terms.append(t);truncs.append(tr)
                g=row['private_joint_geometry'];f=row['contact_sensor_training_terminal_only'];valid+=int(float(x[WRIST_VALID])>.5);contacts+=int(f['wall_force_N']>.2 or f['bottom_force_N']>.5);successes+=int(row['train_proxy']['success_candidate']);unsafe+=int(bool(row['safety']));accepted+=int(row['ik_decision']['status']=='JOINT_TARGET_READY');maxdepth=max(maxdepth,g['depth_m']);minrad=min(minrad,g['entry_radial_m'])
                trace.write(json.dumps({'global_step':progress+k,'actor_obs30':old_obs[-1].tolist(),'ppo_raw_action5':a[0].cpu().tolist(),'ppo_mean_action5':mean_action,'ppo_latent_z5':old_z[-1].tolist(),'old_logp':old_lp[-1],'value_t':values[-1],'value_tp1':next_values[-1],**row},default=str)+'\n')
                k+=1
                if t or tr:
                    if k>=MIN_BATCH:break
                    x=settle()
                else:x=ob['policy'][0].detach().clone().float()
                if k>MIN_BATCH+HORIZON:raise RuntimeError('COMPLETE_EPISODE_BATCH_OVERRUN')
            adv,ret=compute_gae(rewards,values,next_values,terms,truncs,gamma=trainer.cfg.gamma,gae_lambda=trainer.cfg.gae_lambda)
            update=trainer.update(old_obs,old_z,old_lp,ret,adv)
            if not all(torch.isfinite(v).all().item() for v in actor.parameters()):raise RuntimeError('PPO_UPDATED_NONFINITE_PARAMETERS')
            progress+=k;trace.flush();os.fsync(trace.fileno())
            ck=checkpoint(actor,trainer,progress,int(args.seed),Path('/eno/train/output/checkpoints'))
            report={'global_steps':progress,'seed':int(args.seed),'new_geometry_valid_steps':valid,'memory_valid_steps':memory_valid,'memory_only_steps':memory_only,'contact_positive_steps':contacts,'candidate_success_episodes':successes,'unsafe_steps':unsafe,'joint_target_ready_steps':accepted,'max_depth_mm':maxdepth*1000,'min_entry_radial_mm':minrad*1000,'mean_reward':float(np.mean(rewards)),'update':update,'checkpoint':ck}
            result['updates'].append(report);result['completed_steps']=progress-start
            print('[FR3_REAL_PPO_UPDATE] '+json.dumps(report,default=str),flush=True)
            if progress-start<count:x=settle()
        result['status']='TRAIN_SEGMENT_COMPLETE';return 0
    except Exception as exc:
        result.update(error=repr(exc),traceback=traceback.format_exc());print('[FR3_TRAIN_STOP] '+repr(exc),flush=True);return 2
    finally:
        if trace is not None:trace.close()
        if env is not None and hasattr(env.unwrapped,'_formal_stack'):result['reset_records']=env.unwrapped._formal_stack.report
        Path(args.output).write_text(json.dumps(result,indent=2,default=str))
        try:
            if env is not None:env.close()
        finally:simulation_app.close()
