"""Legal per-episode geometry memory; no simulator/scene/reward imports.
Input: one fresh visual geometry result, static camera calibration, encoder FK.
Output: candidate relative line/plane geometry, no depth or tip certification.
"""
import numpy as np

def unit(v):
    v=np.asarray(v,float); n=np.linalg.norm(v)
    if v.shape!=(3,) or not np.isfinite(v).all() or n<1e-9:raise ValueError('BAD_VECTOR')
    return v/n

def vec(v):
    v=np.asarray(v,float)
    if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('BAD_VECTOR')
    return v

def rot(v):
    v=np.asarray(v,float)
    if v.shape!=(3,3) or not np.isfinite(v).all() or not np.allclose(v.T@v,np.eye(3),atol=1e-5) or abs(np.linalg.det(v)-1)>1e-5:raise ValueError('BAD_ROTATION')
    return v

class GeometryMemory:
    def __init__(self,R_LC,t_LC):
        self.R_LC=rot(R_LC).copy();self.t_LC=vec(t_LC).copy();self.reset()
    def reset(self):
        self.samples=[];self.state=None;self.last_frame=None;self.anchor_frame=None;self.spread=None;self.conflict=False
    def observe(self,e,frame,p_B,R_BL):
        p=vec(p_B);R=rot(R_BL);frame=int(frame)
        fresh=self.last_frame is None or frame>self.last_frame
        if self.last_frame is not None and frame<self.last_frame:
            raise ValueError('FRAME_REGRESSION_WITHOUT_RESET')
        self.last_frame=frame
        status='NO_FRESH_VALID_VISUAL'
        if fresh and e.get('valid'):
            try:
                peg,h=e['peg'],e['hole']
                if not peg.get('surface_valid'):raise ValueError('PEG_INVALID')
                if not (float(peg['cylinder_p90_m'])<=.0005 and float(peg['observed_axis_span_m'])>=.012 and float(h['p90_mm'])<=.6 and float(h['coverage_deg'])>=90):raise ValueError('FIT_QUALITY')
                u=unit(self.R_LC@unit(peg['axis_toward_hole_nominal_signed_cv'])); l=self.R_LC@vec(peg['centerline_xyz_m'])+self.t_LC
                # canonical line point nearest fixed flange origin, not a visible endpoint.
                l=l-u*(l@u); c=p+R@(self.R_LC@vec(h['center'])+self.t_LC); n=unit(R@self.R_LC@unit(h['axis']))
                sample=(l,u,c,n)
                if self.state is None:
                    self.samples.append(sample);self.samples=self.samples[-8:];status='COLLECTING'
                    if len(self.samples)==8:
                        a=np.array(self.samples); med=np.median(a,axis=0);med[1]=unit(med[1]);med[3]=unit(med[3]);med[0]-=med[1]*(med[0]@med[1]);
                        spread=[float(np.max(np.linalg.norm(a[:,i]-med[i],axis=1))) for i in range(4)]
                        self.spread=spread
                        # preliminary engineering consistency gates, not calibrated error bounds.
                        if spread[0]<=.0007 and spread[2]<=.0007 and spread[1]<=np.deg2rad(1.5) and spread[3]<=np.deg2rad(1.5):
                            self.state=med;self.anchor_frame=frame;status='INITIALIZED'
                        else:status='UNSTABLE_INITIAL_GEOMETRY'
                else:
                    # This v1 freezes the anchor; contradiction invalidates it instead of silently blending.
                    d=np.linalg.norm(np.asarray(sample)-self.state,axis=1)
                    if d[0]>.0015 or d[2]>.0015 or d[1]>np.deg2rad(3) or d[3]>np.deg2rad(3):self.conflict=True;status='VISUAL_CONFLICT'
                    else:status='VISUAL_CONSISTENT'
            except (KeyError,ValueError,TypeError,FloatingPointError):status='FIT_REJECTED'
        out={'valid':False,'status':status,'frame':frame,'sample_count':len(self.samples),'anchor_frame':self.anchor_frame,'spread':self.spread,'conflict':self.conflict,'source':'wrist_visual_anchor_encoder_fk','tip_certified':False}
        if self.state is None or self.conflict:return out
        l,u,c,n=self.state; pb=p+R@l; ub=unit(R@u)
        if ub@n<.5:return dict(out,status='DEGENERATE_INTERSECTION')
        inter=pb+((c-pb)@n)/(ub@n)*ub; err=c-inter; rr=np.cross(ub,n)
        return dict(out,valid=True,age_frames=frame-self.anchor_frame,entry_error_B_m=err.tolist(),rotation_error_B=rr.tolist(),peg_axis_B=ub.tolist(),hole_axis_B=n.tolist(),hole_center_B_m=c.tolist())
