"""12 legal partial-observation cues from two rendered RGB-D cameras.

The first 42 coordinates of the policy observation are the frozen contract.
This file appends per fixed camera, in order TOP, OBLIQUE:
  blue cue cx, cy, fraction; depth-edge cue cx, cy, strength.
All image features are normalized, clipped and fully sensor-derived. Blue
is an optional weak cue, never a target label or reward. Depth cues remain
available when a material changes. Neither cue implies a located hole.
"""
from __future__ import annotations
import numpy as np

CORE_DIM = 42
PARTIAL_DIM = 12
OBS_DIM = CORE_DIM + PARTIAL_DIM


def _weighted(x: np.ndarray, threshold: float = 0.0) -> tuple[float, float, float]:
    """Weighted image centroid and fractional support, no world coordinates."""
    h, w = x.shape
    weight = np.maximum(np.asarray(x, dtype=np.float64) - threshold, 0)
    weight = np.where(np.isfinite(weight), weight, 0.)
    mass = float(weight.sum())
    if not np.isfinite(mass) or mass <= 1e-9:
        return (0., 0., 0.)
    cx = float((weight.sum(axis=0) @ ((np.arange(w)+.5)*2/w-1))/mass)
    cy = float((weight.sum(axis=1) @ ((np.arange(h)+.5)*2/h-1))/mass)
    strength = float(np.clip(mass / (h*w), 0., 1.))
    return (float(np.clip(cx,-1,1)), float(np.clip(cy,-1,1)), strength)


def cues_from_rgbd(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if rgb.ndim != 3 or rgb.shape[-1] not in (3,4) or rgb.dtype != np.uint8:
        raise ValueError('ACTIVE_RGB_INVALID')
    if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
        raise ValueError('ACTIVE_DEPTH_SHAPE_INVALID')
    if min(depth.shape) < 16:
        raise ValueError('ACTIVE_FRAME_TOO_SMALL')
    r, g, b = [rgb[...,i].astype(np.float32) / 255. for i in range(3)]
    # Weak BLUE evidence: material-dependent, never equated with a hole.
    blue = ((b > .20) & (b > 1.15 * (r + .025)) &
            (b > 1.07 * (g + .025))).astype(np.float32)
    bc = _weighted(blue)
    # Geometry-only edge support, with finite-neighbor masking. A threshold
    # reduces depth quantization noise. No scene category or segmentation API.
    d = depth.astype(np.float32)
    valid = np.isfinite(d) & (d > .05) & (d < 5.)
    safe_d = np.where(valid, d, 0.)
    edge = np.zeros(d.shape, np.float32)
    dx = valid[:,1:] & valid[:,:-1]
    dy = valid[1:,:] & valid[:-1,:]
    gx = np.minimum(np.maximum(np.abs(safe_d[:,1:] - safe_d[:,:-1]) - .008, 0), .05) / .05
    gy = np.minimum(np.maximum(np.abs(safe_d[1:,:] - safe_d[:-1,:]) - .008, 0), .05) / .05
    edge[:,1:] = np.maximum(edge[:,1:], np.where(dx, gx, 0))
    edge[1:,:] = np.maximum(edge[1:,:], np.where(dy, gy, 0))
    ec = _weighted(edge)
    out = np.asarray((*bc, *ec),dtype=np.float32)
    if out.shape!=(6,) or not np.isfinite(out).all():
        raise RuntimeError('ACTIVE_CUES_NONFINITE')
    return out


def pack_obs(core_42, top_rgb, top_depth, oblique_rgb, oblique_depth):
    core = np.asarray(core_42, dtype=np.float32)
    if core.shape != (CORE_DIM,) or not np.isfinite(core).all():
        raise ValueError('ACTIVE_CORE42_INVALID')
    out = np.concatenate((core,cues_from_rgbd(top_rgb,top_depth),
                          cues_from_rgbd(oblique_rgb,oblique_depth)))
    if out.shape!=(OBS_DIM,) or not np.isfinite(out).all():
        raise RuntimeError('ACTIVE_OBS54_INVALID')
    return out
