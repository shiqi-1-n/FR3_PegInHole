"""Legal RGB-D global aperture fallback for existing 42D coarse sensor slot.

Top and oblique are both fixed, calibrated RGB-D cameras. This module NEVER
reads USD/PhysX scene state, randomized episode parameters or private truth.
A failed RGB-D estimation remains invalid; it is never replaced by nominal
hole center or kinematic guesses. The output is an estimate, not a label.
"""
from __future__ import annotations
import math
import numpy as np

class FixedTopFallback:
    def __init__(self, eye_world_m, look_at_world_m, plane_z_m):
        self.eye=np.asarray(eye_world_m,dtype=float)
        self.target=np.asarray(look_at_world_m,dtype=float)
        self.plane_z=float(plane_z_m)
        if (self.eye.shape!=(3,) or self.target.shape!=(3,) or
            not np.isfinite(self.eye).all() or not np.isfinite(self.target).all() or
            not math.isfinite(self.plane_z) or
            np.linalg.norm(self.eye-self.target)<1e-5):
            raise ValueError('TOP_STATIC_CALIB_INVALID')
        self.reset()
    def reset(self):
        self.last_frame=-1
    def fuse(self, raw, *, rgb, depth_m, K, frame, detector=None):
        """Only substitute a valid measured top aperture when oblique failed.
        A detector injection is supported ONLY by offline tests. Production
        calls always use the frozen RGB-D geometry estimator.
        """
        if detector is None:
            from hole_center_estimator import estimate_hole_center as detector
        diag={'source':'oblique' if raw['oblique']['valid'] else 'none',
              'top_frame':None, 'top_valid':False, 'reason':None}
        if int(frame)<=self.last_frame:
            diag['reason']='TOP_STALE_FRAME'
            return raw,diag
        self.last_frame=int(frame)
        diag['top_frame']=int(frame)
        try:
            from types import SimpleNamespace
            cal=SimpleNamespace(K=np.asarray(K,dtype=np.float64),
                eye_world_m=self.eye, look_at_world_m=self.target,
                aperture_plane_z_m=self.plane_z)
            # Isaac Sim image-plane depth is often (H,W,1), while the
            # frozen RGB-D aperture detector expects (H,W). The oblique
            # pipeline already squeezes this channel before detection.
            depth_arr=np.asarray(depth_m)
            if depth_arr.ndim==3 and depth_arr.shape[-1]==1:
                depth_arr=depth_arr[...,0]
            found=detector(rgb,depth_arr,cal)
            if found.get('status')!='VALID':
                diag['reason']=found.get('reason','TOP_NO_VALID_APERTURE')
                return raw,diag
            center=np.asarray(found['center_world_m'],dtype=float)
            if center.shape!=(3,) or not np.isfinite(center).all():
                diag['reason']='TOP_NONFINITE_CENTER'
                return raw,diag
            diag['top_valid']=True
            if not raw['oblique']['valid']:
                ob=raw['oblique']
                ob.update({'valid':True,'fresh':True,'center_world_m':center.tolist(),
                    'reason':None,'age_s':0.0,'source':'top_real_rgbd_fallback'})
                diag['source']='top_real_rgbd_fallback'
            return raw,diag
        except (ValueError,TypeError,RuntimeError,FloatingPointError,IndexError,
                np.linalg.LinAlgError) as exc:
            diag['reason']=type(exc).__name__+':'+str(exc)
            return raw,diag
