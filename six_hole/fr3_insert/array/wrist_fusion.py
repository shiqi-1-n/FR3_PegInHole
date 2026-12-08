"""Offline candidate. All inference arguments are legal depth, q, intrinsics and task ID.
Static FK file must be the exact pinned robot-only model. No simulator dependencies.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from nominal_fr3_kinematics import NominalFR3Model,quat_rot
from sixhole_depth_template import OFF, RIG, points,fit,refine
CHAIN_HASH='c72ca816d558caa2645c8fdd62aea06ff01d590be298ec91b6c3637676884593'
MOUNT_POS=np.array([.09,0,.005])
MOUNT_Q=[.3664346579162378,-.6047525456563286,.6047525456563286,-.3664346579162377]
R_L8_CV=quat_rot(MOUNT_Q)@np.diag([1.,-1.,-1.])

def load_chain(path):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=CHAIN_HASH:raise ValueError('FROZEN_FR3_CHAIN_SHA_MISMATCH')
    # Model constructor requires soft limits; these are non-operational placeholders
    # solely for offline FK, never used to accept or command robot motion.
    return NominalFR3Model(json.loads(b),np.tile([-4.,4.],(7,1)))

def wrist_extrinsics(model,q7):
    p,R=model.fk_link8_B(q7)
    return p+R@MOUNT_POS,R@R_L8_CV

def plane_evidence(depth,K,eye,R):
    depth=np.asarray(depth,float).squeeze();K=np.asarray(K,float);eye=np.asarray(eye,float);R=np.asarray(R,float)
    if depth.ndim!=2 or K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError('DEPTH_OR_K_INVALID')
    if eye.shape!=(3,) or not np.isfinite(eye).all() or R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(R),1,atol=1e-6):raise ValueError('EXTRINSIC_INVALID')
    v,u=np.indices(depth.shape); rays=np.stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)),axis=-1)@R.T
    good=np.isfinite(depth)&(depth>0)&(rays[...,2]<-1e-7)&(eye[2]>.4)
    dist=np.zeros_like(depth);np.divide(.4-eye[2],rays[...,2],out=dist,where=good)
    xy=(eye+dist[...,None]*rays)[...,:2]*1000-np.array([500,0]);z=eye[2]+np.where(good,depth,0)*rays[...,2]
    roi=good&(dist>0)&(abs(xy[...,0])<=101)&(abs(xy[...,1])<=86)
    return xy[roi&(abs(z-.4)<.0012)],xy[roi&(z<.397)]

def solve_evidence(data):
    """One array estimate per scene; candidate thresholds inherited, not certified."""
    if not data:raise ValueError('NO_FRAMES')
    c,sc,sc2,n=fit(data);a=np.concatenate([d[0] for d in data]);b=np.concatenate([d[1] for d in data]);cc=refine(data,c) if n else c.astype(float)
    rim=[];inner=[]
    for h in cc+OFF:
        r=np.linalg.norm(a-h,axis=1);rim.append(int(((r>=11.5)&(r<=14.5)).sum()));inner.append(int((np.linalg.norm(b-h,axis=1)<10.5).sum()))
    direct=np.array(rim)>=10;direct &= np.array(inner)>=5
    centers=np.c_[((cc+OFF)+[500,0])/1000,np.full(6,.4)]
    return dict(array_valid=bool(n>=100 and sc-sc2>=30),centers_candidate_m=centers.tolist(),plane_hits=n,alternative_margin=sc-sc2,rim_hits=rim,interior_hits=inner,direct_support=direct.tolist())

def select_target(array,target_id):
    if type(target_id) is not int or not 1<=target_id<=6:raise ValueError('TARGET_ID')
    valid=bool(array['array_valid'] and array['direct_support'][target_id-1]);center=array['centers_candidate_m'][target_id-1]
    return dict(target_id=target_id,valid=valid,target_candidate_m=center,target_world_m=center if valid else None)

def estimate_arrays(frames,model,q7):
    if not set(frames)<=set(RIG)|{'wrist'}:raise ValueError('UNKNOWN_CAMERA')
    e={n:points(np.asarray(d).squeeze(),np.asarray(k),n) for n,(d,k) in frames.items() if n in RIG}
    out={}
    if e:out['fixed']=solve_evidence(list(e.values()))
    if 'wrist' in frames:
        p,R=wrist_extrinsics(model,q7);e['wrist']=plane_evidence(*frames['wrist'],p,R)
        out['wrist_only']=solve_evidence([e['wrist']]);out['fused']=solve_evidence(list(e.values()))
    return out

class TargetAssociation:
    """Diagnostic identity lock. Does not generate actions or replace PPO.
    Candidate locations must be measured on the nominal mouth plane using legal
    camera geometry. Caller must attest fresh monotonic camera frame IDs.
    Never silently change requested target; no nearest-to-peg target switching.
    """
    def __init__(self,array,target_id,gate_m=.005,ambiguity_m=.002):
        sel=select_target(array,target_id)
        if not sel['valid']:raise ValueError('ARRAY_TARGET_NOT_DIRECTLY_SUPPORTED')
        self._target_id=target_id;self.centers=np.array(array['centers_candidate_m'],float).copy();self.last_frame=-1
        if self.centers.shape!=(6,3) or not np.isfinite(self.centers).all() or not 0<gate_m<.015 or not 0<ambiguity_m<gate_m:raise ValueError('ASSOCIATION_CONFIG')
        self.gate=gate_m;self.margin=ambiguity_m
    def associate(self,candidates,frame):
        if type(frame) is not int or frame<=self.last_frame:return dict(valid=False,reason='STALE_FRAME',target_id=self._target_id)
        self.last_frame=frame
        a=np.asarray(candidates,float).reshape(-1,3)
        if not np.isfinite(a).all():return dict(valid=False,reason='NONFINITE',target_id=self._target_id)
        idx=self._target_id-1; matches=[]
        for i,x in enumerate(a):
            dist=np.linalg.norm(self.centers-x,axis=1);ids=np.argsort(dist)
            if ids[0]==idx and dist[idx]<=self.gate and dist[ids[1]]-dist[idx]>=self.margin:matches.append((float(dist[idx]),i))
        matches.sort()
        if not matches:return dict(valid=False,reason='TARGET_NOT_OBSERVED',target_id=self._target_id)
        if len(matches)>1:return dict(valid=False,reason='MULTIPLE_TARGET_CANDIDATES',target_id=self._target_id)
        return dict(valid=True,reason='MATCH',target_id=self._target_id,candidate_index=matches[0][1],position_m=a[matches[0][1]].tolist())
