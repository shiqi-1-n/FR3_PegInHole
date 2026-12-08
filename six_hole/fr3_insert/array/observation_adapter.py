"""Offline interface candidate, not a simulator runtime or a controller.
No scene object, seed, private geometry or simulator world pose accepted.
Fresh coarse observations are distinct from the persistent target identity anchor.
"""
import numpy as np
from wrist_fusion import wrist_extrinsics, R_L8_CV, MOUNT_POS
from target_fine import measure
from robust_geometry import RobustGeometryMemory
from fresh_observation import encode

class TargetObservationAdapter:
    def __init__(self, model, target_id):
        if type(target_id) is not int or not 1<=target_id<=6: raise ValueError('TARGET_ID')
        self.model=model; self.target_id=target_id
        self.memory=RobustGeometryMemory(R_L8_CV,MOUNT_POS)
        self.reset()
    def reset(self):
        self.anchor=None; self.last_frame=None; self.memory.reset()
    def step(self, qdq14, depth, K, frame, coarse=None, independent_fixed=None, *, fresh=True, healthy=True):
        qdq=np.asarray(qdq14,float)
        if qdq.shape!=(14,) or not np.isfinite(qdq).all(): raise ValueError('QDQ14')
        if type(frame) is not int or (self.last_frame is not None and frame<self.last_frame): raise ValueError('FRAME_REGRESSION')
        wf=bool(fresh and (self.last_frame is None or frame>self.last_frame)); self.last_frame=frame
        def center(v):
            if v is None:return None
            if v.get('target_id')!=self.target_id:raise ValueError('TARGET_ID_MISMATCH')
            if not v.get('valid') or not (v.get('fresh') or v.get('historical_static_anchor')):return None
            a=np.asarray(v['target_world_m'],float)
            if a.shape!=(3,) or not np.isfinite(a).all() or abs(a[2]-.4)>1e-6:raise ValueError('CENTER')
            return a
        c=center(coarse); fixed=center(independent_fixed)
        if independent_fixed is not None and (independent_fixed.get('source')!='fixed' or not independent_fixed.get('fresh') or independent_fixed.get('historical_static_anchor')):raise ValueError('INDEPENDENT_FIXED_REQUIRED')
        if c is not None and self.anchor is None:self.anchor=c.copy()
        conflict=bool(self.anchor is not None and any(np.linalg.norm(v-self.anchor)>.005 for v in (c,fixed) if v is not None))
        if conflict:
            # Fail closed: do not emit a stale or contradictory observation as current.
            c=None; e={'valid':False,'reason':'TARGET_ANCHOR_CONFLICT'}
        elif self.anchor is None:e={'valid':False,'reason':'NO_TARGET_ANCHOR'}
        else:
            e=measure(depth,K,self.model,qdq[:7],self.anchor,fresh=wf,healthy=healthy)
            e=dict(e,valid=bool(e.get('valid') and e.get('relative_valid')))
            if e['valid']:
                eye,RBC=wrist_extrinsics(self.model,qdq[:7]); h=np.asarray(e['hole_center_B_m'],float)
                e['hole']={'center':(RBC.T@(h-eye)).tolist(),'axis':(RBC.T@np.array([0.,0.,-1.])).tolist(),'p90_mm':e['p90_mm'],'coverage_deg':e['coverage_deg']}
                e['entry_error_B_m']=(RBC@np.asarray(e['entry_error_cv_m'])).tolist(); e['rotation_error_B']=(RBC@np.asarray(e['rotation_error_cv'])).tolist()
        p,R=self.model.fk_link8_B(qdq[:7]); nominal_tip=p+R@np.array([0.,0.,.04])
        # Wrist-only and fused estimates are not independent evidence for wrist memory.
        e,mem=self.memory.observe_checked(e,frame,p,R,fixed)
        if conflict: mem=dict(mem,valid=False,status='TARGET_ANCHOR_CONFLICT')
        absolute=np.zeros(54,np.float32); absolute[:14]=qdq
        if c is not None: absolute[14:17]=c/.1;absolute[32]=1;absolute[40]=int(bool(coarse.get("fresh")))
        obs=encode(absolute,nominal_tip,e,mem)
        return {'obs30':obs,'geometry':e,'memory':mem,'coarse_fresh':bool(c is not None and coarse.get('fresh')),'coarse_available':bool(c is not None),'target_id':self.target_id,'conflict':conflict}
