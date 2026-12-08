"""Private training scalar only. Never imported by the legal observation encoder."""
import math
from shallow_training_scalar import TrainingScalarShaper,ShallowFeedback

def smooth(v):
    t=max(0.,min(1.,float(v)));return t*t*(3-2*t)

def risk_weight(depth,clearance):
    return smooth((.003+depth)/.003)*smooth((.0003-clearance)/.0003)

class FreshShaper(TrainingScalarShaper):
    def step(self,depth_m,radial_m,*,unsafe=False,force=None,tilt_rad=0.,clearance_m):
        d,r,t,c=map(float,(depth_m,radial_m,tilt_rad,clearance_m))
        if not all(math.isfinite(x) for x in (d,r,t,c)) or r<0:raise ValueError('INVALID_PRIVATE_GEOMETRY')
        if not isinstance(force,dict) or not force.get('sample_is_valid') or not all(math.isfinite(float(force[k])) for k in ('wall_force_N','bottom_force_N','net_force_N')):raise ValueError('INVALID_CONTACT')
        w=risk_weight(d,c);dz=de=0.
        if self.prev_depth is not None:
            dz=min(d,.020)-min(self.prev_depth,.020)
            de=self.effective_error(self.prev_radial,self.prev_tilt)-self.effective_error(r,t)
        self.prime(d,r,t)
        return ShallowFeedback(120*dz,1000*de,0.,1.-w,False,-240*max(0.,dz)*w)
