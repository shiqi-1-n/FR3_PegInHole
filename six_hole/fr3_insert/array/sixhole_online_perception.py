"""Legal-only six-hole perception. No simulator object or scoring input."""
import numpy as np
from wrist_fusion import plane_evidence,wrist_extrinsics,solve_evidence,select_target
from sixhole_depth_template import points,fit,OFF
from source_selection import choose_target
from observation_adapter import TargetObservationAdapter

def fast_array(data):
    # Same global 1mm template search and evidence gates. Do sub-mm refinement
    # only at initial acquisition; coarse stream remains quantized at 1mm.
    c,sc,sc2,n=fit(data)
    a=np.concatenate([v[0] for v in data]);b=np.concatenate([v[1] for v in data]);rim=[];inner=[]
    for h in c+OFF:
        r=np.linalg.norm(a-h,axis=1);rim.append(int(((r>=11.5)&(r<=14.5)).sum()));inner.append(int((np.linalg.norm(b-h,axis=1)<10.5).sum()))
    direct=(np.asarray(rim)>=10)&(np.asarray(inner)>=5)
    return dict(array_valid=bool(n>=100 and sc-sc2>=30),centers_candidate_m=np.c_[((c+OFF)+[500,0])/1000,np.full(6,.4)].tolist(),plane_hits=n,alternative_margin=sc-sc2,rim_hits=rim,interior_hits=inner,direct_support=direct.tolist())

def select_after_lock(arrays,target_id,anchor):
    """Only current independent fixed evidence can corroborate Wrist.
    Static array prior is used to infer a target from >=2 other supported holes.
    The historical anchor is never passed to the memory as fresh fixed evidence.
    """
    accepted={};diagnostic={};fixed_conflict=False
    for name,a in arrays.items():
        candidate=np.asarray(a['centers_candidate_m'][target_id-1],float)
        distance=float(np.linalg.norm(candidate-anchor))
        direct=bool(a['direct_support'][target_id-1]); count=sum(bool(x) for x in a['direct_support'])
        supported=bool(a['array_valid'] and (direct or (name=='fixed' and count>=2)))
        compatible=bool(distance<=.005)
        diagnostic[name]=dict(candidate_m=candidate.tolist(),anchor_distance_mm=distance*1000,direct=direct,supported_holes=count,supported=supported,compatible=compatible)
        if name=='fixed' and supported and not compatible:fixed_conflict=True
        if supported and compatible:
            accepted[name]=dict(target_id=target_id,valid=True,source=name,fresh=True,target_world_m=candidate.tolist(),reason='DIRECT_SUPPORT' if direct else 'INDEPENDENT_ARRAY_INFERENCE',direct_support=direct,supported_holes=count)
    independent=accepted.get('fixed')
    selected=next((accepted[n] for n in ('fixed','fused','wrist_only') if n in accepted),None)
    if selected is None:
        selected=dict(target_id=target_id,valid=True,source='history',fresh=False,historical_static_anchor=True,target_world_m=np.asarray(anchor).tolist(),reason='STATIC_VISUAL_ANCHOR_FK')
    return selected,independent,diagnostic,fixed_conflict

class OnlinePerception:
    def __init__(self,model,target_id):
        self.model=model;self.target_id=target_id;self.adapter=TargetObservationAdapter(model,target_id);self.reset()
    def reset(self):
        self.adapter.reset();self.frames={};self.fixed_conflict_count=0;self.identity_invalid=False
    def step(self,qdq,data):
        fresh={};ev={}
        for n,(d,k,i,h) in data.items():
            if n in self.frames and i<self.frames[n]:raise RuntimeError('CAMERA_FRAME_REGRESSION')
            fresh[n]=bool(h and i>self.frames.get(n,-1));self.frames[n]=i
            if not fresh[n]:continue
            if n=='wrist':eye,R=wrist_extrinsics(self.model,qdq[:7]);ev[n]=plane_evidence(d,k,eye,R)
            else:ev[n]=points(np.asarray(d).squeeze(),k,n)
        fixed=[ev[n] for n in ('top','oblique') if n in ev]
        arrays={};solve=solve_evidence if self.adapter.anchor is None else fast_array
        if fixed:arrays['fixed']=solve(fixed)
        if 'wrist' in ev:
            arrays['wrist_only']=solve([ev['wrist']]);arrays['fused']=solve(fixed+[ev['wrist']]) if fixed else arrays['wrist_only']
        diag={};fixed_conflict=False;independent=None
        if self.adapter.anchor is None:
            sel=choose_target(arrays,self.target_id);sel['fresh']=bool(sel['valid'])
            if sel['valid'] and fixed:
                _,independent,diag,fixed_conflict=select_after_lock(arrays,self.target_id,np.asarray(sel['target_world_m']))
        else:
            sel,independent,diag,fixed_conflict=select_after_lock(arrays,self.target_id,self.adapter.anchor)
        # Eight successive qualified fixed-camera contradictions (missing or weak
        # frames are not votes). Do not silently reassign the locked target.
        if fixed_conflict:self.fixed_conflict_count+=1
        elif independent is not None:self.fixed_conflict_count=0
        if self.fixed_conflict_count>=8:self.identity_invalid=True
        if self.identity_invalid:
            sel=dict(target_id=self.target_id,valid=False,fresh=False,source=None,target_world_m=None,reason='PERSISTENT_INDEPENDENT_ANCHOR_CONFLICT');independent=None
        d,k,i,h=data['wrist'];result=self.adapter.step(qdq,d,k,i,sel,independent,fresh=fresh['wrist'],healthy=h and not self.identity_invalid)
        if self.identity_invalid:
            result['obs30'][14:30]=0;result['geometry']=dict(result['geometry'],valid=False,reason='PERSISTENT_INDEPENDENT_ANCHOR_CONFLICT');result['memory']=dict(result['memory'],valid=False,status='PERSISTENT_INDEPENDENT_ANCHOR_CONFLICT');result['coarse_fresh']=False;result['coarse_available']=False
        result.update(selection=sel,independent_fixed=independent,frames=dict(self.frames),fresh=fresh,arrays=arrays,source_diagnostics=diag,anchor=None if self.adapter.anchor is None else self.adapter.anchor.tolist(),identity_invalid=self.identity_invalid,fixed_conflict_count=self.fixed_conflict_count,conflict=bool(fixed_conflict or any(v['supported'] and not v['compatible'] for v in diag.values()) or sel.get('reason')=='CROSS_VIEW_CONFLICT'))
        return result
