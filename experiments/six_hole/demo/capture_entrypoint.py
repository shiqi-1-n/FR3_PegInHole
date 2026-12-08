"""Six-hole E eval only. No optimizer, training, or oracle motion."""
import os,json,hashlib,traceback,inspect,time
from pathlib import Path
import numpy as np,torch
from ppo_core import deterministic_action,TASK,SCHEMA
from phase1a_runtime import approach_ablation
from ppo_core import ActorCritic
from legal_training_reward import HORIZON,FIXED_HOME_Q7
from sixhole_eval_stack import SixHoleStack
from sixhole_runtime import plate_forces
from flange_phase1a_contract import validate_flange_for_phase1a
from private_geometry_feedback import geometry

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



def run_sixhole(args,cfg_class,env_class,rgbd_rig,geom,mount_path,app):
    import omni.usd
    root=Path(args.output).parent;root.mkdir(parents=True,exist_ok=True);env=None
    plan=json.loads((Path(__file__).parent/'plan.json').read_text());target=int(os.environ['FR3_SIX_TARGET_ID']);r=dict(status='ERROR',seed=int(args.seed),target_id=target,policy_loaded=False,training_updates=0,physical_success_certified=False,diagnostic_only=False,truth_used_by_reset=False,private_geometry_scoring_only=True,task='SIXHOLE_X_XY_TAPER_DEV',observation_schema=SCHEMA,horizon=HORIZON)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    try:
        assert args.mode=='formal-phase1a' and args.wrist_view_preset=='compact_up20' and args.gravity_ff=='off' and os.environ['FR3_COURSE']=='fixed_home' and os.environ['FR3_MODE']=='eval' and os.environ['FR3_ABLATION_VARIANT']=='E' and HORIZON==4096
        import importlib
        mods={}
        for n,h in {**plan['E_loaded_modules'],**{k[:-3]:v for k,v in plan['E_overlays'].items()}}.items():
            m=importlib.import_module(n);p=inspect.getfile(m);assert sha(p)==h,'LOADED_E_SOURCE_DRIFT '+n;mods[n]={'path':p,'sha256':h}
        (root/'loaded_modules.json').write_text(json.dumps(mods,indent=2));ckpath=os.environ['FR3_CHECKPOINT'];digest=sha(ckpath);assert digest==plan['parent']['sha256'],'CHECKPOINT_DRIFT'
        cfg=cfg_class();cfg.scene.num_envs=1;cfg.seed=int(args.seed);cfg.sim.device=args.device or 'cuda:0';cfg.sim.gravity=(0,0,-9.81);cfg.observation_space=30
        cfg.episode_length_s=max(float(cfg.episode_length_s),(HORIZON+100)*float(cfg.sim.dt)*int(cfg.decimation))
        env=env_class(cfg=cfg);u=env.unwrapped;r['robot']=validate_flange_for_phase1a(u);u.configure_fixed_rgbd_views();r['private_scene']=u.episode_truth;r['usd_checks']=u.usd_checks
        assert set(u.rgbd_cameras)=={'top','oblique','wrist'} and u.peg_contact_sensor is not None
        stack=SixHoleStack(u,geom,{'stage':omni.usd.get_context().get_stage(),'ob_eye':rgbd_rig['oblique'][0],'ob_target':rgbd_rig['oblique'][1],'top_eye':rgbd_rig['top'][0],'top_target':rgbd_rig['top'][1],'mount_path':mount_path},args,target);u._formal_stack=stack
        env.reset(seed=int(args.seed));stable=0
        for _ in range(100):
            ob,_,term,trunc,_=env.step(torch.zeros((1,5),device=u.device));q,dq,why,lag=stack.legal_encoder_safety()
            if why or bool(term.any()) or bool(trunc.any()):raise RuntimeError('RESET_SETTLE_UNSAFE')
            stable=stable+1 if lag<=.008 and np.max(np.abs(dq))<=.04 else 0
            if stable>=8:break
        assert stable>=8,'RESET_SETTLE_UNSTABLE';stack.audit_reset();x=ob['policy'][0].detach().clone().float()
        assert tuple(x.shape)==(30,) and torch.isfinite(x).all() and np.allclose(x.cpu().numpy(),stack.last_policy_obs,atol=1e-7,rtol=0)
        f=plate_forces(u,.05);assert max(f['plate_peak_N'],f['pedestal_peak_N'],f['link8_net_peak_N'])<=.2,'RESET_CONTACT_INVALID'
        v=u.measure_peg_tip_oracle();r['initial_private_geometry']=geometry(v['tip_world_xyz_m'],v['peg_axis_world_xyz'],u.episode_truth['all_hole_centers_private_m'][target-1]);r['reset_audit']=stack.report[-1]
        ck=torch.load(ckpath,map_location='cpu',weights_only=True);assert ck['task']==TASK and ck['observation_schema']==SCHEMA and ck['global_steps']==100734
        actor=ActorCritic(obs_dim=30).to(u.device);actor.load_state_dict(ck['policy_state_dict'],strict=True);actor.eval();actor.requires_grad_(False);r.update(policy_loaded=True,loaded_checkpoint_sha256=digest)
        start=time.perf_counter();maxdepth=-1.;maxplate=0.;maxped=0.;wr=mem=co=fresh_co=history_co=0;minrad=1.;lat=[]
        frames=root/'video_frames';frames.mkdir(exist_ok=False);frame_index=0
        with (root/'transition_private.jsonl').open('x') as trace:
            for j in range(HORIZON):
                assert stack.ready and np.allclose(x.cpu().numpy(),stack.last_policy_obs,atol=1e-7,rtol=0),'OBS_TIMING_DRIFT'
                base=x.cpu().numpy().copy();pre_global={k:stack.last_global_diagnostic[k] for k in ('source','reason','coarse_fresh','coarse_available','independent_fixed','anchor','frames')};ax,spec=approach_ablation(base,bool(stack.last_absolute_obs54[40]>.5),'E');stack.eval_approach_spec=spec;assert spec['coarse_fresh']==pre_global['coarse_fresh']
                # Read already-rendered RGB before action; never capture an auto-reset frame.
                if j%3==0:
                    demo_frame(u,frames,frame_index);frame_index+=1
                a=deterministic_action(actor,torch.as_tensor(ax,device=u.device,dtype=x.dtype));ob,_,term,trunc,_=env.step(a);row=stack.last_phase1_step
                assert row['policy_step']==j+1 and np.allclose(row['actor_action5'],a[0].cpu().numpy(),atol=1e-7,rtol=0) and bool(term.any())==row['terminated'] and bool(trunc.any())==row['truncated']
                trace.write(json.dumps(dict(base_actor_obs30=base.tolist(),actor_obs30=ax.tolist(),pre_legal_global=pre_global,approach_ablation=spec,ppo_raw_action5=a[0].cpu().tolist(),**row),allow_nan=False)+'\n');trace.flush()
                g=row['private_joint_geometry'];f=row['contact'];maxdepth=max(maxdepth,g['depth_m']);minrad=min(minrad,g['entry_radial_m']);maxplate=max(maxplate,f['plate_peak_N']);maxped=max(maxped,f['pedestal_peak_N']);co+=int(base[17]>.5);fresh_co+=int(spec['coarse_fresh']);history_co+=int(pre_global['source']=='history');wr+=int(base[23]>.5);mem+=int(base[28]>.5);lat.append(row['legal_global']['latency_ms'])
                if (j+1)%100==0:print('[FR3_SIX_T_PROGRESS] '+json.dumps(dict(seed=args.seed,target_id=target,steps=j+1,depth_mm=g['depth_m']*1000,entry_radial_mm=g['entry_radial_m']*1000,coarse_fresh_steps=fresh_co,history_coarse_steps=history_co,wrist_valid_steps=wr,memory_valid_steps=mem,perception_ms_p50=float(np.median(lat)))),flush=True)
                if row['terminated'] or row['truncated']:break
                x=ob['policy'][0].detach().clone().float()
            os.fsync(trace.fileno())
        assert row['terminated'] or row['truncated'],'HORIZON_NOT_TERMINATED';assert sha(ckpath)==digest,'CHECKPOINT_CHANGED'
        r.update(status='SIXHOLE_E_EVAL_COMPLETE',steps=j+1,candidate_success=bool(row['success']),unsafe=bool(row['safety']),reason=row['reason'],last_private_geometry=g,wrong_hole_ids=row['wrong_hole_ids'],hold_steps=row['private_hold_steps'],max_depth_m=maxdepth,min_entry_radial_m=minrad,plate_peak_N=maxplate,pedestal_peak_N=maxped,coarse_valid_steps=co,coarse_fresh_steps=fresh_co,history_coarse_steps=history_co,legal_target_abort=bool('LEGAL_TARGET_INFORMATION_LOST_ABORT' in row['safety']),wrist_valid_steps=wr,memory_valid_steps=mem,perception_ms_p50=float(np.median(lat)),perception_ms_p95=float(np.percentile(lat,95)),elapsed_s=time.perf_counter()-start)
        print('[FR3_SIX_T_SCENE_RESULT] '+json.dumps({k:r[k] for k in ('seed','target_id','steps','candidate_success','unsafe','reason','memory_valid_steps')}),flush=True);return 0
    except Exception as ex:
        r.update(error=repr(ex),traceback=traceback.format_exc());print('[FR3_SIX_T_SCENE_ERROR] '+repr(ex),flush=True);return 1
    finally:
        Path(args.output).write_text(json.dumps(r,indent=2,default=str)+'\n')
        try:
            if env is not None:env.close()
        finally:app.close()
