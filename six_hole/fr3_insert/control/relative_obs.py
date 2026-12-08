"""Pure legal observation transform: q-derived nominal tip, not true mounted peg."""
import numpy as np
SCALE_M = .1
SCHEMA = 'FR3_NEARHOLE_RGBD54_V5_DEPTH_RELATIVE_XY2MM'

def encode(absolute54, tip_B_m):
    x = np.asarray(absolute54, dtype=np.float32)
    p = np.asarray(tip_B_m, dtype=float)
    if x.shape != (54,) or p.shape != (3,) or not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError('RELATIVE_OBSERVATION_INVALID')
    out = x.copy()
    if x[32] > .5:
        out[14:17] = (x[14:17].astype(float)*SCALE_M-p)/SCALE_M
    else:
        out[14:17] = 0.
    return out
