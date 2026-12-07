from pathlib import Path
import argparse,tempfile,zipfile,atexit
import os,sys,tarfile,json,io,collections,dataclasses
import numpy as np,torch
torch.set_num_threads(1)
parser=argparse.ArgumentParser(description='Offline refactor equivalence; no simulator')
parser.add_argument('--evidence',type=Path,required=True,help='Original E independent100 tar.gz')
parser.add_argument('--output',type=Path,default=None)
args=parser.parse_args()
repo=Path(__file__).resolve().parents[3]
new=repo/'single_hole'
tmp=tempfile.TemporaryDirectory(prefix='fr3-frozen-reference-');atexit.register(tmp.cleanup)
old=Path(tmp.name)
with zipfile.ZipFile(repo/'experiments/single_hole/archive/frozen_runtime.zip') as z:z.extractall(old)
sys.path[:0]=[str(old/'src/runtime'),str(old/'src/simulation/src'),str(old/'src/robotics/src'),str(new)]
import ppo_core,phase1a_runtime,nominal_ik_bridge,nominal_fr3_kinematics,action_contract,private_geometry_feedback,depth_peg_candidate,depth_hole_candidate,rgbd_geometry,joint_memory,fresh_observation
from fr3_insert import policy,runtime,kinematics,control,perception,memory,observation,metrics
ck=torch.load(new/'checkpoints/E_100734.pt',weights_only=True,map_location='cpu');a=ppo_core.ActorCritic(obs_dim=30);b=policy.ActorCritic(obs_dim=30);a.load_state_dict(ck['policy_state_dict']);b.load_state_dict(ck['policy_state_dict']);a.eval();b.eval()
def eq(x,y):
 if isinstance(x,np.ndarray) or isinstance(y,np.ndarray):np.testing.assert_array_equal(x,y)
 elif dataclasses.is_dataclass(x):eq(dataclasses.asdict(x),dataclasses.asdict(y))
 elif isinstance(x,dict):
  assert x.keys()==y.keys(),(x.keys(),y.keys())
  for k in x:eq(x[k],y[k])
 elif isinstance(x,(tuple,list)):
  assert len(x)==len(y)
  for p,q in zip(x,y):eq(p,q)
 else:assert x==y,(x,y)
counts=collections.Counter(); maxrec=0.; maxmap=0.
chain=json.loads((new/'assets/verified_nominal_chain.json').read_text());limits=np.array([[-2.8,2.8],[-1.7,1.7],[-2.8,2.8],[-3.,-.05],[-2.8,2.8],[-.01,3.7],[-2.8,2.8]])
ma=nominal_fr3_kinematics.NominalFR3Model(chain,limits);mb=kinematics.NominalFR3Model(chain,limits)
ka=nominal_ik_bridge.IKConfig(.012,.035,.025,.003,.012,300);kb=kinematics.IKConfig(.012,.035,.025,.003,.012,300)
with tarfile.open(args.evidence,'r|gz') as tar:
 for m in tar:
  if '/E/e_independent_' not in m.name:continue
  if m.name.endswith('/transition_private.jsonl'):
   xs=[];rec=[]
   for i,line in enumerate(tar.extractfile(m)):
    r=json.loads(line);x=np.asarray(r['base_actor_obs30'],np.float32);f=r['approach_ablation']['coarse_fresh'];u,sa=phase1a_runtime.approach_ablation(x,f,'E');v,sb=runtime.approach_ablation(x,f,'E');eq(u,v);eq(sa,sb);counts['action_mapping_rows']+=1;maxmap=max(maxmap,float(np.max(abs(v-np.asarray(r['actor_obs30'])))));xs.append(v);rec.append(r['ppo_raw_action5'])
    if i==0:
     q=np.asarray(r['q7']);eq(ma.fk_link8_B(q),mb.fk_link8_B(q));eq(ma.jac_link8_B(q),mb.jac_link8_B(q));counts['fk_jacobian_pairs']+=1
     cfg=dict(max_xy_step_m=sa['xy_scale_mm']*.001,max_z_step_m=.00012,max_tilt_step_rad=.000175,workspace_lower_B_m=(.25,-.16,.414),workspace_upper_B_m=(.78,.16,.88),no_wrist_safe_nominal_tip_z_B_m=.378)
     kwargs=dict(tip_offset_link8_m=(0,0,.04),wrist_relative_valid=False,wrist_relative_age_s=float('inf'),wrist_estimated_radial_m=0.,wrist_estimated_tilt_rad=0.)
     d=nominal_ik_bridge.solve_action5_to_joints(r['ppo_raw_action5'],q,ma,action_contract.ActionConfig(**cfg),ka,**kwargs);eq(d,kinematics.solve_action5_to_joints(r['ppo_raw_action5'],q,mb,control.ActionConfig(**cfg),kb,**kwargs));counts['ik_pairs']+=1
   xx=torch.from_numpy(np.asarray(xs,np.float32))
   with torch.no_grad():
    y1=torch.tanh(a.actor(xx));y2=torch.tanh(b.actor(xx));assert torch.equal(y1,y2);maxrec=max(maxrec,float(torch.max(torch.abs(y2-torch.tensor(rec,dtype=torch.float32)))))
   counts['actor_rows']+=len(xs);counts['trace_cases']+=1
   if counts['trace_cases']%10==0:print('TRACE',counts['trace_cases'],counts['actor_rows'],flush=True)
  elif m.name.endswith('/wrist_reset_000_rgbd.npz') and counts['depth_frame_pairs']<12:
   d=np.load(io.BytesIO(tar.extractfile(m).read()));rgb,dep,K=d['rgb'],d['depth'],d['K']
   eq(depth_peg_candidate.detect_peg_depth(dep,K),perception.detect_peg_depth(dep,K));eq(depth_hole_candidate.detect_hole(dep,K),perception.detect_hole(dep,K));counts['depth_frame_pairs']+=1
   eq(rgbd_geometry.observe(rgb[...,:3],dep,K),perception.observe(rgb[...,:3],dep,K));counts['wrist_relative_pairs']+=1
   try:x=joint_memory.estimate_joint_memory(rgb=rgb,depth_m=dep,intrinsics_3x3_px=K,camera_healthy=True)
   except Exception as e:
    try:memory.estimate_joint_memory(rgb=rgb,depth_m=dep,intrinsics_3x3_px=K,camera_healthy=True)
    except Exception as f:assert type(e)==type(f) and str(e)==str(f);counts['joint_memory_rejection_pairs']+=1
    else:raise AssertionError('memory exception mismatch')
   else:eq(x,memory.estimate_joint_memory(rgb=rgb,depth_m=dep,intrinsics_3x3_px=K,camera_healthy=True));counts['joint_memory_pairs']+=1
rng=np.random.default_rng(821)
for i in range(1000):
 x=rng.uniform(-1,1,54).astype(np.float32);p=rng.uniform(-.1,.1,3);g={'valid':bool(i%2),'entry_error_B_m':rng.uniform(-.01,.01,3),'rotation_error_B':rng.uniform(-.1,.1,3),'gap_proxy_m':.025};m={'valid':bool(i%3),'entry_error_B_m':rng.uniform(-.01,.01,3),'rotation_error_B':rng.uniform(-.1,.1,3),'age_frames':i}
 eq(fresh_observation.encode(x,p,g,m),observation.encode_actor30(x,p,g,m));counts['encoder_pairs']+=1
 tip=np.array([.5,0,.4])+rng.uniform(-.005,.005,3);axis=np.array([.01,.02,-1]);hole=[.5,0,.4];g1=private_geometry_feedback.geometry(tip,axis,hole);g2=metrics.geometry(tip,axis,hole);eq(g1,g2);eq(private_geometry_feedback.candidate(g1,False,0.),metrics.candidate(g2,False,0.));counts['scorer_pairs']+=1
result={'status':'OFFLINE_EQUIVALENCE_PASS','counts':dict(counts),'actor_new_old_exact_equal':True,'actor_historical_max_abs_difference_cpu_batch':maxrec,'mapping_recorded_max_abs_difference':maxmap,'actual_physx_run':False,'ik_inputs':'first recorded q/action per case, identical test soft limits; not a replay of original joint commands','physical_success_certified':False};print(json.dumps(result,indent=2),flush=True)
if args.output is not None:args.output.write_text(json.dumps(result,indent=2)+'\n')
