#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FR3 SECOND VERSION: diagnostic unified legal RGB-D Observation (no training).

No environment object, privileged fields, camera world pose reads, Fabric, USD,
PhysX, manual camera synchronization, or robot control. Fixed image dimensions
and calibration come from caller's static second-generation configuration.

Important: heterogeneous frames (Oblique WORLD vs Wrist OPTICAL) remain tagged.
This is a structured diagnostic interface, NOT an approved PPO actor tensor.
"""
from __future__ import annotations

from typing import Any
from pathlib import Path
import hashlib
import numpy as np
from hole_center_estimator import ObliqueCalibration, estimate_hole_center
from sidewall import estimate as estimate_sidewall
import time
from nominal_wrist_axis_prior import WristNominalPriorObserver
from joint_memory import estimate_joint_memory

# Original SECOND-generation frozen Oblique detector: independent holdout 20/20.
_OBLIQUE_SHA256 = 'a44e710744cd5415a6ba61d2a451710b3cf77d3ee9abad422ea6e1f632b51ed1'
if hashlib.sha256((Path(__file__).parent/'hole_center_estimator.py').read_bytes()).hexdigest() != _OBLIQUE_SHA256:
    raise RuntimeError('FROZEN_OBLIQUE_DETECTOR_CHANGED_STOP')


def _zero3():
    return [0.0, 0.0, 0.0]


def _age(step: int, last_good: int | None, dt: float):
    return -1.0 if last_good is None else round((step - last_good) * dt, 6)


def _rgbd(rgb, depth):
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or depth.ndim != 2 or depth.shape != rgb.shape[:2]):
        raise ValueError(f'RGBD_INPUT_SHAPE rgb={rgb.shape} depth={depth.shape}')
    return rgb, depth


class UnifiedObservationV01:
    """One environment only. Reset on EVERY episode reset.

    The default wrist_period_steps=4 is a diagnostic scheduling choice; it is
    NOT real-time assurance. Full joint fitting can exceed the 50 ms control
    cycle even at 5 Hz. Keep it off the synchronous PPO action critical path.
    """
    def __init__(self, *, oblique_eye_world_m, oblique_look_at_world_m,
                 oblique_plane_z_m=0.4, control_dt_s=0.05,
                 wrist_period_steps=4):
        if not (0 < float(control_dt_s) <= 0.25):
            raise ValueError('CONTROL_DT_INVALID')
        if not isinstance(wrist_period_steps, int) or wrist_period_steps < 1:
            raise ValueError('WRIST_PERIOD_INVALID')
        self.dt = float(control_dt_s)
        self.wrist_period = wrist_period_steps
        self.calib_static = (np.array(oblique_eye_world_m, dtype=np.float64),
                             np.array(oblique_look_at_world_m, dtype=np.float64),
                             float(oblique_plane_z_m))
        if (self.calib_static[0].shape != (3,) or self.calib_static[1].shape != (3,)
                or not np.isfinite(self.calib_static[0]).all()
                or not np.isfinite(self.calib_static[1]).all()):
            raise ValueError('OBLIQUE_STATIC_CALIBRATION_INVALID')
        self._wrist = WristNominalPriorObserver()  # no FK; legal peg prior only
        self.reset()

    def reset(self):
        self._last_step = 0
        self._last_oblique_frame = -1
        self._last_wrist_frame = -1
        self._last_good = {'oblique': None, 'peg': None, 'hole': None, 'relative': None}
        self._wrist.reset()

    def observe(self, *, step: int, qdq14,
                oblique_rgb, oblique_depth_m, oblique_K,
                oblique_healthy: bool, oblique_frame: int,
                wrist_rgb, wrist_depth_m, wrist_K,
                wrist_healthy: bool, wrist_frame: int) -> dict[str, Any]:
        if not isinstance(step, (int, np.integer)) or int(step) <= self._last_step:
            raise ValueError('STEP_MUST_INCREASE_RESET_AT_EPISODE_BOUNDARY')
        step = int(step)
        self._last_step = step
        qdq = np.asarray(qdq14, dtype=np.float64)
        if qdq.shape != (14,) or not np.isfinite(qdq).all():
            raise ValueError('LEGAL_ENCODER_QDQ14_INVALID')

        ob = {'valid': False, 'center_world_m': _zero3(),
              'frame': 'world', 'fresh': False, 'reason': 'NOT_OBSERVED',
              'age_s': _age(step, self._last_good['oblique'], self.dt)}
        wf = {'peg_valid': False, 'hole_valid': False, 'relative_valid': False,
              'peg_tip_proxy_cw_m': _zero3(), 'peg_axis_toward_hole_cw': _zero3(),
              'hole_center_cw_m': _zero3(), 'hole_minus_peg_cw_m': _zero3(),
              'frame': 'wrist_optical_cv', 'fresh': False,
              'joint_method': 'NOT_RUN', 'joint_reason': 'NOT_SCHEDULED',
              'peg_reason': 'NOT_SCHEDULED',
              'v03_hole_reason': 'NOT_SCHEDULED',
              'v03_relative_reason': 'NOT_SCHEDULED',
              'v03_input_reason': 'NOT_SCHEDULED',
              'hole_prior_reason': 'NOT_SCHEDULED',
              'peg_top_cropped': False, 'hole_bottom_cropped': False,
              'peg_age_s': _age(step, self._last_good['peg'], self.dt),
              'hole_age_s': _age(step, self._last_good['hole'], self.dt),
              'relative_age_s': _age(step, self._last_good['relative'], self.dt)}
        # Genuine frame counters and health are supplied by normal RGB-D sensors.
        if isinstance(oblique_frame, (int, np.integer)) and int(oblique_frame) > self._last_oblique_frame:
            self._last_oblique_frame = int(oblique_frame)
            ob['fresh'] = True
            if oblique_healthy:
                try:
                    rgb, dep = _rgbd(oblique_rgb, oblique_depth_m)
                    cal = ObliqueCalibration(
                        K=np.asarray(oblique_K, dtype=np.float64),
                        eye_world_m=self.calib_static[0],
                        look_at_world_m=self.calib_static[1],
                        aperture_plane_z_m=self.calib_static[2])
                    started = time.perf_counter()
                    fit = estimate_sidewall(dep, cal.K, eye=cal.eye_world_m,
                                            target=cal.look_at_world_m,
                                            plane_z=cal.aperture_plane_z_m,
                                            fresh=True, healthy=True)
                    ob['depth_fit'] = dict(fit, latency_ms=(time.perf_counter()-started)*1000)
                    result = dict(fit, status='VALID' if fit.get('valid') else 'INVALID')
                    if result.get('status') == 'VALID':
                        x = np.asarray(result['center_world_m'], dtype=np.float64)
                        if x.shape != (3,) or not np.isfinite(x).all():
                            raise ValueError('OBLIQUE_NONFINITE')
                        ob.update({'valid': True, 'center_world_m': x.tolist(), 'reason': None})
                        self._last_good['oblique'] = step
                    else:
                        ob['reason'] = result.get('reason', 'INVALID_ESTIMATE')
                except (ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
                    ob['reason'] = f'{type(exc).__name__}: {exc}'
            else:
                ob['reason'] = 'SENSOR_UNHEALTHY'
        else:
            ob['reason'] = 'STALE_FRAME_COUNTER'
        ob['age_s'] = _age(step, self._last_good['oblique'], self.dt)

        # Run expensive wrist geometry on designated sampling steps only.
        wrist_due = ((step - 1) % self.wrist_period == 0)
        if wrist_due:
            if isinstance(wrist_frame, (int, np.integer)) and int(wrist_frame) > self._last_wrist_frame:
                self._last_wrist_frame = int(wrist_frame)
                wf['fresh'] = True
                if wrist_healthy:
                    try:
                        rgb, dep = _rgbd(wrist_rgb, wrist_depth_m)
                        v03 = self._wrist.observe(
                            rgb=rgb, depth_m=dep, intrinsics_3x3_px=wrist_K,
                            camera_healthy=True, frame_counter=int(wrist_frame), step=step,
                            q_arm_rad=qdq[:7])
                        wf['peg_reason'] = v03['peg']['reason']
                        # Read-only diagnostics from the existing legal RGB-D observer.
                        # V03 and frozen joint geometry have separate failure causes.
                        wf['v03_hole_reason'] = v03['hole']['reason']
                        wf['v03_relative_reason'] = v03['relative']['reason']
                        wf['v03_input_reason'] = v03.get('input_reason')
                        wf['hole_prior_reason'] = v03.get('nominal_prior_audit', {}).get('hole_prior_reason')
                        wf['peg_top_cropped'] = bool(v03['peg'].get('top_cropped', False))
                        wf['hole_bottom_cropped'] = bool(v03['hole'].get('opening_bottom_cropped', False))
                        if v03['peg']['tip_valid']:
                            wf['peg_valid'] = True
                            wf['peg_tip_proxy_cw_m'] = v03['peg']['tip_center_proxy_xyz_m']
                            wf['peg_axis_toward_hole_cw'] = v03['peg']['axis_toward_hole_unit']
                        if v03['hole']['valid']:
                            wf['hole_valid'] = True
                            wf['hole_center_cw_m'] = v03['hole']['opening_center_xyz_m']
                        if v03['relative']['valid']:
                            wf['relative_valid'] = True
                            wf['hole_minus_peg_cw_m'] = v03['relative']['hole_minus_peg_tip_xyz_m']
                        # Original frozen JOINT geometry provides valid nearhole
                        # result without an unverified FK. Does not use truth.
                        joint = estimate_joint_memory(
                            rgb=rgb, depth_m=dep, intrinsics_3x3_px=wrist_K,
                            camera_healthy=True)
                        wf['joint_method'] = joint.get('status', 'UNKNOWN')
                        wf['joint_reason'] = ','.join(joint.get('rejection_reasons', [])) or None
                        if joint['status'] == 'CANDIDATE_3D_GEOMETRY':
                            wf['peg_valid'] = True
                            wf['hole_valid'] = True
                            wf['relative_valid'] = True
                            wf['peg_tip_proxy_cw_m'] = joint['peg']['tip_center_proxy_xyz_m']
                            wf['peg_axis_toward_hole_cw'] = joint['peg']['axis_toward_hole_unit']
                            wf['hole_center_cw_m'] = joint['hole']['opening_center_xyz_m']
                            wf['hole_minus_peg_cw_m'] = joint['relative']['hole_minus_peg_tip_xyz_m']
                            wf['source'] = 'frozen_original_joint_rgbd_geometry'
                        else:
                            wf['source'] = 'wrist_v03_independent_candidates'
                    except (ValueError, TypeError, RuntimeError, FloatingPointError,
                            np.linalg.LinAlgError, IndexError) as exc:
                        wf['joint_method'] = 'REJECTED'
                        wf['joint_reason'] = f'{type(exc).__name__}: {exc}'
                else:
                    wf['joint_reason'] = 'SENSOR_UNHEALTHY'
            else:
                wf['joint_reason'] = 'STALE_FRAME_COUNTER'
        # On unsampled / invalid steps: zero coordinates; masks false, not
        # fabricated from previous RGB-D or private environment state.
        for key, flag in [('peg', 'peg_valid'), ('hole', 'hole_valid'),
                          ('relative', 'relative_valid')]:
            if wf[flag]:
                self._last_good[key] = step
            wf[key + '_age_s'] = _age(step, self._last_good[key], self.dt)

        out = {'format': 'FR3_V2_UNIFIED_OBS_V01_STRUCTURED_DIAGNOSTIC',
               'step': step, 'qdq14': qdq.astype(np.float32).tolist(),
               'oblique': ob, 'wrist': wf, 'wrist_scheduled': wrist_due,
               'precision_geometry_fresh': bool(wf['relative_valid'] and wf['fresh']),
               'descent_authorized_by_this_module': False,
               'not_actor_training_ready': True,
               'information_boundary': 'RGBD_STATIC_CALIB_ENCODERS_ONLY_NO_ORACLE'}
        return out
