#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Second-generation FR3: in-memory, fail-closed Wrist RGB-D observation adapter.

Uses only RGB, depth, camera intrinsics, sensor health, frame counters, and
OPTIONAL nominal axis priors computed by the caller from joint FK, static wrist
calibration and the fixed vertical hole-axis convention.  Priors must NEVER be
computed from true peg mounting, true object poses, PhysX or oracle trajectories.

This module imports geometry primitives unchanged from the supplied offline
baseline.  It never reads disk images, diagnostic report.json, USD or Fabric.
It does not drive the robot.  Returned geometric candidates are NOT certified
millimetre-accuracy measurements.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

_BASELINE = Path(__file__).resolve().parent / 'baseline' / 'offline_rgbd_geometry.py'
_BASELINE_SHA256 = '908f5f007893db075fe7087ca88598c28c57ca1260fe565a26961d5db2776dae'
if hashlib.sha256(_BASELINE.read_bytes()).hexdigest() != _BASELINE_SHA256:
    raise RuntimeError('FROZEN_WRIST_BASELINE_SHA256_MISMATCH')
_spec = importlib.util.spec_from_file_location('_fr3_wrist_frozen_geometry_v02', _BASELINE)
assert _spec is not None and _spec.loader is not None
_geo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_geo)


def _zero3() -> list[float]:
    return [0.0, 0.0, 0.0]


def _new_result(frame_counter: int, step: int) -> dict[str, Any]:
    return {
        'schema': 'FR3_WRIST_MEMORY_OBS_V02',
        'coordinate_frame': 'wrist_optical_cv_xright_ydown_zforward',
        'length_unit': 'm', 'angle_unit': 'rad',
        'frame_counter': int(frame_counter), 'step': int(step),
        'fresh': False, 'input_valid': False, 'input_reason': None,
        'peg': {'surface_valid': False, 'tip_valid': False, 'reason': 'NOT_OBSERVED',
                'axis_line_unoriented': _zero3(), 'axis_toward_hole_unit': _zero3(),
                'centerline_xyz_m': _zero3(), 'tip_center_proxy_xyz_m': _zero3(),
                'radius_m': 0.0, 'cylinder_p90_m': 0.0, 'top_cropped': False},
        'hole': {'surface_valid': False, 'valid': False, 'reason': 'NOT_OBSERVED',
                 'opening_center_xyz_m': _zero3(), 'axis_into_hole_unit': _zero3(),
                 'top_plane_p95_m': 0.0, 'opening_bottom_cropped': False},
        'relative': {'valid': False, 'reason': 'DEPENDENT_OBSERVATION_INVALID',
                     'hole_minus_peg_tip_xyz_m': _zero3(), 'radial_offset_m': 0.0,
                     'axial_gap_m': 0.0, 'axis_tilt_rad': 0.0},
        'access_control': 'rgbd_intrinsics_health_framecounter_nominal_axis_priors_only',
    }


def _norm_prior(prior, name: str):
    if prior is None:
        return None
    a = np.asarray(prior, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-8:
        raise ValueError(f'{name}_INVALID')
    return _geo._normalize(a)


def _estimate_peg(rgb, depth_m, K, valid, prior, obj):
    p = obj['peg']
    try:
        r, g, b = (rgb[:, :, i].astype(np.int16) for i in range(3))
        yellow = (r > 160) & (g > 130) & ((g-b) > 40) & ((r-b) > 55) & ((r-g) > 3)
        yellow = _geo._largest_component(yellow, 800)
        if float(np.mean(valid[yellow])) < 0.95:
            raise ValueError('PEG_LOCAL_DEPTH_INVALID')
        points = _geo._unproject(depth_m, K)[yellow & valid]
        if len(points) < 800:
            raise ValueError('PEG_TOO_FEW_DEPTH_POINTS_BEFORE_GATE')
        z = points[:, 2]
        z_median = float(np.median(z))
        z_mad = float(np.median(np.abs(z-z_median)))
        depth_gate = float(min(0.060, max(0.025, 8.0 * 1.4826 * z_mad)))
        keep = np.abs(z-z_median) <= depth_gate
        if int(keep.sum()) < 800 or float(np.mean(keep)) < 0.90:
            raise ValueError('PEG_DEPTH_CONTAMINATION_EXCESSIVE')
        points = points[keep]
        axis, centerline, radius, p90 = _geo._fit_cylinder(points)
        if abs(radius - _geo.PEG_RADIUS_NOMINAL_M) > 0.0025:
            raise ValueError('PEG_RADIUS_MISMATCH')
        if p90 > 0.0015:
            raise ValueError('PEG_CYLINDER_FIT_RESIDUAL_HIGH')
        p['surface_valid'] = True
        p['axis_line_unoriented'] = axis.tolist()
        p['centerline_xyz_m'] = centerline.tolist()
        p['radius_m'] = float(radius)
        p['cylinder_p90_m'] = float(p90)
        p['top_cropped'] = bool(yellow[0].any())
        p['reason'] = 'AXIS_SIGN_UNRESOLVED_WITHOUT_LEGAL_NOMINAL_PRIOR'
        if prior is None:
            return
        if abs(float(np.dot(axis, prior))) < 0.75:
            p['reason'] = 'PEG_AXIS_INCONSISTENT_WITH_NOMINAL_PRIOR'
            return
        if float(np.dot(axis, prior)) < 0.0:
            axis = -axis
        ts = (points-centerline) @ axis
        tip_proxy = centerline + float(np.percentile(ts, 99.7))*axis
        p['axis_toward_hole_unit'] = axis.tolist()
        p['tip_center_proxy_xyz_m'] = tip_proxy.tolist()
        p['tip_valid'] = True
        p['reason'] = None
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        p['reason'] = f'{type(exc).__name__}: {exc}'


def _estimate_hole(rgb, depth_m, K, valid, prior, obj):
    h = obj['hole']
    try:
        r, g, b = (rgb[:, :, i].astype(np.int16) for i in range(3))
        blue = ((b-r) > 30) & ((g-r) > 30) & (g > 120) & (b > 150)
        bright = blue & (r > 103) & (g > 180) & (b > 205)
        bright = _geo._largest_component(bright, 1200)
        if float(np.mean(valid[bright])) < 0.95:
            raise ValueError('HOLE_LOCAL_DEPTH_INVALID')
        xyz = _geo._unproject(depth_m, K)
        plane_ctr, normal, rms, p95, inliers = _geo._fit_plane(xyz[bright & valid])
        if p95 > 0.001:
            raise ValueError('HOLE_TOP_PLANE_RESIDUAL_HIGH')
        h['surface_valid'] = True
        h['top_plane_p95_m'] = float(p95)
        if prior is None:
            h['reason'] = 'HOLE_AXIS_PRIOR_REQUIRED_FOR_SIGNED_DEPTH_REFINEMENT'
            return
        if abs(float(np.dot(normal, prior))) < 0.75:
            h['reason'] = 'HOLE_PLANE_AXIS_INCONSISTENT_WITH_FIXED_AXIS_PRIOR'
            return
        if float(np.dot(normal, prior)) < 0:
            normal = -normal
        initial_uv, contour, ellipse, bottom_partial = _geo._opening_from_bright_mask(bright)
        uv, fit = _geo._refine_opening_with_depth(
            initial_uv, K, xyz, valid, blue, plane_ctr, normal)
        if bottom_partial and (fit['refined_balanced_loss'] > 0.020 or
                               fit['recessed_pixels'] < 800 or fit['plane_pixels'] < 1500 or
                               uv[1] > valid.shape[0]-16):
            raise ValueError('HOLE_OPENING_PARTIAL_DEPTH_EVIDENCE_WEAK')
        center = _geo._pixel_plane_intersection(*uv, K, plane_ctr, normal)
        sampled = contour[::max(1, len(contour)//100), 0, :]
        circle_pts = np.stack([_geo._pixel_plane_intersection(float(u), float(v), K, plane_ctr, normal)
                               for u, v in sampled])
        diameter = 2.0 * float(np.median(np.linalg.norm(circle_pts-center, axis=1)))
        if bottom_partial and not 0.020 <= diameter <= 0.026:
            raise ValueError('HOLE_OPENING_PARTIAL_DIAMETER_INCONSISTENT')
        if not 0.016 <= diameter <= 0.030:
            raise ValueError('HOLE_OPENING_DIAMETER_IMPLAUSIBLE')
        h['valid'] = True
        h['reason'] = None
        h['opening_center_xyz_m'] = center.tolist()
        h['axis_into_hole_unit'] = normal.tolist()
        h['opening_bottom_cropped'] = bool(bottom_partial)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        h['reason'] = f'{type(exc).__name__}: {exc}'
        h['valid'] = False
        h['opening_center_xyz_m'] = _zero3()
        h['axis_into_hole_unit'] = _zero3()


def _estimate_relative(obj):
    r = obj['relative']
    peg = obj['peg']; hole = obj['hole']
    if not peg['tip_valid'] or not hole['valid']:
        return
    disp = np.array(hole['opening_center_xyz_m']) - np.array(peg['tip_center_proxy_xyz_m'])
    n = np.array(hole['axis_into_hole_unit'])
    axis = np.array(peg['axis_toward_hole_unit'])
    gap = float(np.dot(disp, n))
    if not 0.001 <= gap <= 0.1:
        r['reason'] = 'AXIAL_GAP_IMPLAUSIBLE'
        return
    lateral = disp - gap*n
    r['valid'] = True
    r['reason'] = None
    r['hole_minus_peg_tip_xyz_m'] = disp.tolist()
    r['radial_offset_m'] = float(np.linalg.norm(lateral))
    r['axial_gap_m'] = gap
    r['axis_tilt_rad'] = float(np.arccos(np.clip(np.dot(axis, n), -1, 1)))


class WristMemoryObserver:
    """Single-env stateful frame freshness guard. Call reset() on every RL reset."""
    def __init__(self):
        self.reset()

    def reset(self):
        self._last_step = -1
        self._last_frame = -1

    def observe(self, *, rgb, depth_m, intrinsics_3x3_px, camera_healthy: bool,
                frame_counter: int, step: int,
                peg_axis_into_hole_prior_cw=None, hole_axis_into_hole_prior_cw=None):
        result = _new_result(frame_counter, step)
        if not isinstance(frame_counter, (int, np.integer)) or not isinstance(step, (int, np.integer)):
            result['input_reason'] = 'FRAME_COUNTER_AND_STEP_MUST_BE_INTEGER'
            return result
        if step <= self._last_step or frame_counter <= self._last_frame:
            result['input_reason'] = 'STALE_OR_REPEATED_FRAME_OR_STEP'
            return result
        self._last_step = int(step)
        self._last_frame = int(frame_counter)
        result['fresh'] = True
        if not camera_healthy:
            result['input_reason'] = 'CAMERA_HEALTH_FAILED'
            return result
        try:
            rgb = np.asarray(rgb)
            depth = np.asarray(depth_m)
            K = np.asarray(intrinsics_3x3_px, dtype=np.float64)
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or
                    depth.ndim != 2 or depth.shape != rgb.shape[:2] or
                    K.shape != (3, 3) or not np.isfinite(K).all() or
                    min(K[0, 0], K[1, 1]) < 10 or not np.isfinite(K[0, 2:3]).all()):
                raise ValueError('INPUT_SHAPE_OR_INTRINSICS_INVALID')
            peg_prior = _norm_prior(peg_axis_into_hole_prior_cw, 'PEG_AXIS_PRIOR')
            hole_prior = _norm_prior(hole_axis_into_hole_prior_cw, 'HOLE_AXIS_PRIOR')
            depth = depth.astype(np.float64, copy=False)
            valid = np.isfinite(depth) & (depth >= _geo.DEPTH_VALID_MIN_M) & (depth < _geo.DEPTH_VALID_MAX_M)
            result['input_valid'] = True
        except (ValueError, TypeError) as exc:
            result['input_reason'] = f'{type(exc).__name__}: {exc}'
            return result
        # Independent branches. One failed detector never erases the other.
        _estimate_peg(rgb, depth, K, valid, peg_prior, result)
        _estimate_hole(rgb, depth, K, valid, hole_prior, result)
        _estimate_relative(result)
        return result
