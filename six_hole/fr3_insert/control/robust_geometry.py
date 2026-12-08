"""Frozen-policy development probe: sensor-only cross-camera validation.
Static scene and rigid mount assumption; no private scene data or action gates.
"""
import numpy as np
from geometry_memory import GeometryMemory, vec, rot, unit

CROSS_XY_M = .005  # candidate engineering threshold, not calibrated uncertainty

class RobustGeometryMemory(GeometryMemory):
    def reset(self):
        super().reset()
        self.coarse_conflict = False

    def observe_checked(self, e, frame, p_B, R_BL, coarse_B):
        p=vec(p_B); R=rot(R_BL); frame=int(frame)
        coarse=None if coarse_B is None else vec(coarse_B)
        cross=None; anchor_cross=None; delta=None
        if self.state is not None and coarse is not None:
            anchor_cross=float(np.linalg.norm((coarse-self.state[2])[:2]))
            # Suppress memory until fresh independent evidence agrees again.
            # Never replace the frozen anchor based on a single observation.
            self.coarse_conflict=anchor_cross>CROSS_XY_M
        reason='NO_VALID_WRIST'; accepted=False
        if e.get('valid') and (self.last_frame is None or frame>self.last_frame):
            try:
                peg,h=e['peg'],e['hole']
                if not peg.get('surface_valid') or not (float(peg['cylinder_p90_m'])<=.0005 and float(peg['observed_axis_span_m'])>=.012 and float(h['p90_mm'])<=.6 and float(h['coverage_deg'])>=90):
                    raise ValueError('FIT_QUALITY')
                u=unit(self.R_LC@unit(peg['axis_toward_hole_nominal_signed_cv']))
                l=self.R_LC@vec(peg['centerline_xyz_m'])+self.t_LC; l-=u*(l@u)
                c=p+R@(self.R_LC@vec(h['center'])+self.t_LC); n=unit(R@self.R_LC@unit(h['axis']))
                sample=np.asarray((l,u,c,n))
                if coarse is not None: cross=float(np.linalg.norm((c-coarse)[:2]))
                if self.coarse_conflict: reason='ANCHOR_COARSE_CONFLICT'
                elif cross is not None and cross>CROSS_XY_M: reason='WRIST_COARSE_REJECT'
                elif self.state is None and coarse is None: reason='INITIALIZATION_NEEDS_FRESH_COARSE'
                elif self.state is not None:
                    d=np.linalg.norm(sample-self.state,axis=1); delta=d.tolist()
                    if d[0]>.0015 or d[2]>.0015 or d[1]>np.deg2rad(3) or d[3]>np.deg2rad(3): reason='WRIST_ANCHOR_REJECT'
                    else: accepted=True
                else: accepted=True
                if accepted: reason='ACCEPTED'
            except (KeyError,ValueError,TypeError,FloatingPointError): reason='FIT_REJECTED'
        # Do not mix contradictory initialization candidates. Missing frames alone
        # do not clear previously collected independent corroborated samples.
        if self.state is None and reason=='WRIST_COARSE_REJECT': self.samples=[]
        filtered=dict(e)
        if not accepted: filtered.update(valid=False,reason=reason,raw_valid=bool(e.get('valid')),raw_reason=e.get('reason'))
        memory=super().observe(filtered,frame,p,R)
        if self.conflict: raise RuntimeError('UNEXPECTED_PERMANENT_CONFLICT')
        if self.coarse_conflict: memory.update(valid=False,status='ANCHOR_COARSE_SUPPRESSED')
        elif reason=='WRIST_ANCHOR_REJECT' and memory.get('valid'): memory['status']='WRIST_REJECTED_ANCHOR_RETAINED'
        memory['perception_gate']={'schema':'CROSS_CAMERA_FROZEN_ANCHOR_V1','wrist_status':reason,'raw_wrist_valid':bool(e.get('valid')),'wrist_accepted':accepted,'coarse_available':coarse is not None,'cross_xy_m':cross,'anchor_cross_xy_m':anchor_cross,'anchor_delta':delta,'coarse_conflict':self.coarse_conflict,'cross_threshold_m':CROSS_XY_M}
        return filtered,memory
