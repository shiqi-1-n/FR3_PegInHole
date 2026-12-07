"""Local arithmetic + mock loop test; not Isaac Lab verification."""
import importlib.util,sys,types,math,os,tempfile,json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
# Avoid a real Torch requirement on host for mocked loop only.
class Array:
    def __init__(self,x):self.x=np.asarray(x)
    def __getitem__(self,k):return Array(self.x[k])
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.x
sys.modules['torch']=types.SimpleNamespace(tensor=lambda *a,**k:None)
sys.modules['nominal_fr3_kinematics']=types.SimpleNamespace(quat_rot=lambda q:np.eye(3))
import single_physics_probe as p
N=types.SimpleNamespace
h=np.array([.5,0,.4]);v=np.array([0.,0.,-1.]);
for dep in (-25,-1,0,20,30,30.25,31):
    e=p.envelope(h+[0,0,-dep/1000],v,h)
    assert abs(e['deepest_cap_depth_mm']-dep)<1e-9
    assert abs(e['bottom_overlap_bound_mm']-max(0,dep-30))<1e-9
    assert e['bore_radial_excess_bound_mm']==0
for dep in (-.25,.2,.6):
    e=p.envelope(h+[.003,0,-dep/1000],v,h)
    assert abs(e['rim_vertical_overlap_bound_mm']-max(0,dep))<1e-9
    if dep>=0:assert abs(e['bore_radial_excess_bound_mm']-1.5)<1e-9
# Test tilted cap support and conservative bounds with sampled cylinder points.
rng=np.random.default_rng(42)
for i in range(128):
    ang=rng.uniform(0,.1);ax=np.array([math.sin(ang),0,-math.cos(ang)])
    tip=h+np.array([rng.uniform(-.003,.003),0,rng.uniform(-.032,.005)])
    e=p.envelope(tip,ax,h);b=np.array([math.cos(ang),0,math.sin(ang)]);c=np.array([0,1,0])
    t=np.linspace(0,.04,81);theta=np.linspace(0,2*math.pi,181);points=tip[None,None,:]-t[:,None,None]*ax[None,None,:]+.01*(np.cos(theta)[None,:,None]*b+np.sin(theta)[None,:,None]*c)
    assert (h[2]-points[:,:,2].min())*1000 <= e['deepest_cap_depth_mm']+1e-8
    depth=h[2]-points[:,:,2];rads=np.linalg.norm(points[:,:,:2]-h[:2],axis=2);inside=(depth>=0)&(depth<=.030)
    if inside.any():assert max(0,(rads[inside].max()-.0115)*1000)<=e['bore_radial_excess_bound_mm']+1e-8
@dataclass(frozen=True)
class Cfg:
    no_wrist_safe_nominal_tip_z_B_m:float=.378
    workspace_lower_B_m:tuple=(.25,-.16,.414)
class Model:
    def soft_limits7(self):return np.array([[-2.,2.]]*7)
    def fk_link8_B(self,q):return np.array([.5,0,.4-q[0]]),np.eye(3)
class Sim:
    def __init__(self,case):
        self.case=case; self.surf=.03 if case=='bottom' else 0.; self.q=np.array([-.025]+[0.]*6);self.ref=self.q.copy();self.data=N();self.sensor=N(data=N());self.refresh()
    def refresh(self):
        depth=self.q[0];contact=depth>=self.surf-1e-10
        self.data.body_link_pos_w=Array([[[.5,0,.4-depth]]]);self.data.body_link_quat_w=Array([[[1.,0,0,0]]]);self.data.joint_pos=Array([self.q]);self.data.joint_vel=Array([[0.]*7]);f=np.zeros((1,1,2,3));f[0,0,1 if self.case=='bottom' else 0,2]=float(contact);self.sensor.data.force_matrix_w=Array(f);self.sensor.data.net_forces_w=Array(f.sum(axis=2))
    def step(self,render=False):self.q[0]=min(self.surf,self.ref[0],self.q[0]+.000005);self.refresh()
for case in ('bottom','rim'):
    sim=Sim(case);os.environ['FR3_PHYSICS_CASE']=case;stack=N(end_id=0,model=Model(),latch=N(target=sim.ref),nominal_tip_offset_link8_m=[0,0,0],action_cfg=Cfg())
    def pre(action):sim.ref[0]+=.00006;stack.last_decision={'status':'JOINT_TARGET_READY'}
    stack.pre_physics=pre
    u=N(cfg=N(sim=N(dt=1/240),decimation=12),device='cpu',episode_truth={'hole_center_world_m':[.5+p.CASES[case],0,.4],'mount_xy_in_link8_m':[0,0],'mount_roll_pitch_deg':[0,0]},usd_checks={},robot=N(data=sim.data),arm_ids=list(range(7)),tip_link_local_m=np.zeros(3),axis_link_local=v,peg_contact_sensor=sim.sensor,sim=sim,scene=N(write_data_to_sim=lambda:None,update=lambda dt:None),_apply_action=lambda:None)
    with tempfile.TemporaryDirectory() as root:
        result=p.run_probe(u,stack,N(HOLE_DEPTH_M=.03,PEG_LENGTH_M=.04),Path(root))
        assert result['contact_response_candidate'],result
        assert stack.action_cfg==Cfg()
        rows=[json.loads(line) for line in (Path(root)/'physics_substeps.jsonl').open()]
        assert len(rows)==result['samples']+1
        print(case,result['samples'],result['stop_reason'])
print('10 vertical/offset analytic checks, 128 tilted geometry bounds, 2 mock control loops passed. NOT ISAAC SIM.')
