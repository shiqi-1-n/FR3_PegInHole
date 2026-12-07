"""FR3 observation: final E inference implementation."""
from __future__ import annotations

# Active Visual Features
import numpy as np

CORE_DIM = 42
PARTIAL_DIM = 12
ACTIVE_OBS_DIM = CORE_DIM + PARTIAL_DIM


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
    if out.shape!=(ACTIVE_OBS_DIM,) or not np.isfinite(out).all():
        raise RuntimeError('ACTIVE_OBS54_INVALID')
    return out

# Fresh Observation
OBS_DIM=30
SCHEMA="FR3_FRESH_NEARHOLE30_V1"
WRIST_VALID=23
MEMORY_VALID=28

def encode_actor30(absolute54,nominal_tip,new_geometry,memory):
    x=np.asarray(absolute54,dtype=np.float32); p=np.asarray(nominal_tip,float)
    if x.shape!=(54,) or p.shape!=(3,) or not np.isfinite(x).all() or not np.isfinite(p).all():raise ValueError("INVALID_INPUT")
    y=np.zeros(OBS_DIM,np.float32); y[:14]=x[:14]
    if x[32]>.5:
        r=x[14:17].astype(float)*.1-p
        y[14:17]=np.clip(r/np.array([.1,.1,.04]),-2,2);y[17]=1
    if new_geometry.get('valid'):
        e=np.asarray(new_geometry['entry_error_B_m'],float); r=np.asarray(new_geometry['rotation_error_B'],float)
        if e.shape!=(3,) or r.shape!=(3,) or not np.isfinite(np.r_[e,r,float(new_geometry['gap_proxy_m'])]).all():raise ValueError('INVALID_WRIST')
        y[18:23]=np.clip([e[0]/.002,e[1]/.002,r[0]/.05,r[1]/.05,float(new_geometry['gap_proxy_m'])/.04],-2,2);y[23]=1
    if memory.get('valid'):
        e=np.asarray(memory['entry_error_B_m'],float);r=np.asarray(memory['rotation_error_B'],float);age=float(memory['age_frames'])
        if e.shape!=(3,) or r.shape!=(3,) or age<0 or not np.isfinite(np.r_[e,r,age]).all():raise ValueError('INVALID_MEMORY')
        y[24:28]=np.clip([e[0]/.002,e[1]/.002,r[0]/.05,r[1]/.05],-2,2);y[28]=1;y[29]=min(age/1200,1)
    if not np.isfinite(y).all():raise ValueError('NONFINITE_OBSERVATION')
    return y

# Geometry Obs
from fr3_insert.perception import observe
XY_SCALE_M=.002
def pack_geometry54(core,w,o,R,previous_frame):
    rgb,depth,K,frame=w
    fresh=previous_frame is None or int(frame)>int(previous_frame)
    e=observe(rgb[...,:3],depth,K,fresh=fresh)
    v=np.zeros(6,dtype=np.float32)
    if e.get('valid'):
        R=np.asarray(R,float)
        if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5):raise ValueError('GEOMETRY_BAD_ROTATION')
        xy=R@np.asarray(e['entry_error_cv_m'],float)
        rot=R@np.asarray(e['rotation_error_cv'],float)
        v[:5]=np.clip([xy[0]/XY_SCALE_M,xy[1]/XY_SCALE_M,rot[0]/.05,rot[1]/.05,e['gap_proxy_m']/.04],-1,1)
        if not np.isfinite(v).all():raise ValueError('GEOMETRY_NONFINITE')
        v[5]=1
        e.update(entry_error_B_m=xy.tolist(),rotation_error_B=rot.tolist())
    out=np.r_[np.asarray(core,np.float32),v,cues_from_rgbd(o[0],o[1])].astype(np.float32)
    if out.shape!=(54,) or not np.isfinite(out).all():raise ValueError('GEOMETRY_OBS54_INVALID')
    return out,e,int(frame) if previous_frame is None else max(int(frame),int(previous_frame))

# Formal Core
from dataclasses import dataclass
from typing import Mapping, Any
import math

ACTOR_DIM = 42
OBS_WHITELIST = frozenset({'format','step','qdq14','oblique','wrist',
                         'wrist_scheduled','precision_geometry_fresh',
                         'descent_authorized_by_this_module','not_actor_training_ready',
                         'information_boundary'})


def _vector(v, n: int, name: str):
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'{name}_INVALID')
    return a


def _rotation(v, name):
    a = np.asarray(v, dtype=np.float64)
    if (a.shape != (3,3) or not np.isfinite(a).all()
        or not np.allclose(a.T @ a, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(a), 1.0, atol=1e-5)):
        raise ValueError(f'{name}_INVALID')
    return a


def _mask_value(value, valid, n, name):
    if not valid:
        return np.zeros(n, dtype=np.float64)
    return _vector(value,n,name)


@dataclass(frozen=True)
class StaticCalibration:
    """B<-W is a declared static robot-base mounting calibration, NOT body-state truth."""
    base_from_world_rot: tuple
    base_from_world_origin_m: tuple
    link8_from_wrist_cv_rot: tuple
    max_wrist_age_s: float = 0.10
    max_oblique_age_s: float = 0.30

    def __post_init__(self):
        _rotation(self.base_from_world_rot, 'STATIC_R_BW')
        _vector(self.base_from_world_origin_m, 3, 'STATIC_B_WORLD_ORIGIN')
        _rotation(self.link8_from_wrist_cv_rot, 'STATIC_R_L8_CV')
        if not (0 < self.max_wrist_age_s <= 1 and 0 < self.max_oblique_age_s <= 1):
            raise ValueError('MAX_OBSERVATION_AGE_INVALID')


@dataclass(frozen=True)
class ActorFeatures:
    values: np.ndarray  # float32, (42,) exact, no private truth
    wrist_relative_fresh: bool
    wrist_relative_valid: bool
    wrist_radial_m: float
    wrist_tilt_rad: float
    oblique_valid: bool
    masks: tuple[bool,bool,bool,bool]


class LegalActorBuilder:
    """Only accepts UnifiedObservationV01 fields + nominal q-only model.

    Actor packing:
    q/dq (14), Oblique hole_B (3), Wrist relative_C (3), peg_tip_C (3),
    peg_axis_C (3), hole_center_C (3), nominal hole_axis_C (3),
    masks (4), ages (4), freshness (2) -> 42.
    Every unavailable measured position is zeroed; masks must be checked.
    Optical coordinates are NOT silently interpreted as base coordinates.
    """
    def __init__(self, calib: StaticCalibration, nominal_model):
        self.calib = calib
        self.model = nominal_model
        self.R_BW = _rotation(calib.base_from_world_rot,'R_BW')
        self.p_BW = _vector(calib.base_from_world_origin_m,3,'P_BW')
        self.R_L8_C = _rotation(calib.link8_from_wrist_cv_rot,'R_L8_C')

    def build(self, raw: Mapping[str,Any]) -> ActorFeatures:
        if not isinstance(raw,Mapping) or set(raw)-OBS_WHITELIST:
            raise ValueError('UNEXPECTED_OBSERVATION_FIELD_STOP')
        if raw.get('information_boundary') != 'RGBD_STATIC_CALIB_ENCODERS_ONLY_NO_ORACLE':
            raise ValueError('OBSERVATION_PROVENANCE_NOT_VERIFIED')
        qdq = _vector(raw['qdq14'],14,'QDQ14')
        q = qdq[:7]
        # Link8 rotation from offline-validated nominal model based ONLY on q.
        _, R_B_L8 = self.model.fk_link8_B(q.copy())
        R_B_L8 = _rotation(R_B_L8, 'Q_ONLY_NOMINAL_FK')
        R_B_C = R_B_L8 @ self.R_L8_C
        world_down_B = self.R_BW @ np.array([0.,0.,-1.])
        hole_axis_C = R_B_C.T @ world_down_B
        hole_axis_C /= np.linalg.norm(hole_axis_C)
        ob, wr = raw['oblique'], raw['wrist']
        if not isinstance(ob,Mapping) or not isinstance(wr,Mapping):
            raise ValueError('CAMERA_OBSERVATION_INVALID')
        def valid_age(mapping, mask, age_name, max_age):
            age=float(mapping.get(age_name,-1.))
            return bool(mask) and math.isfinite(age) and 0. <= age <= max_age
        ob_valid = valid_age(ob, ob.get('valid',False),'age_s',self.calib.max_oblique_age_s)
        peg_valid = valid_age(wr,wr.get('peg_valid',False),'peg_age_s',self.calib.max_wrist_age_s)
        hole_valid = valid_age(wr,wr.get('hole_valid',False),'hole_age_s',self.calib.max_wrist_age_s)
        rel_valid = valid_age(wr,wr.get('relative_valid',False),'relative_age_s',self.calib.max_wrist_age_s)
        if rel_valid and not (peg_valid and hole_valid):
            raise ValueError('RELATIVE_REQUIRES_VALID_PEG_AND_HOLE')
        if ob_valid:
            ob_world=_vector(ob['center_world_m'],3,'OBLIQUE_WORLD_CENTER')
            ob_base=self.R_BW @ ob_world+self.p_BW
        else:
            ob_base=np.zeros(3)
        rel=_mask_value(wr.get('hole_minus_peg_cw_m'),rel_valid,3,'WRIST_RELATIVE')
        tip=_mask_value(wr.get('peg_tip_proxy_cw_m'),peg_valid,3,'WRIST_TIP')
        axis=_mask_value(wr.get('peg_axis_toward_hole_cw'),peg_valid,3,'WRIST_AXIS')
        if peg_valid:
            a=np.linalg.norm(axis)
            if not (0.9<a<1.1): raise ValueError('PEG_AXIS_NOT_UNIT')
            axis/=a
        hole=_mask_value(wr.get('hole_center_cw_m'),hole_valid,3,'WRIST_HOLE')
        masks=(ob_valid,peg_valid,hole_valid,rel_valid)
        radial=tilt=float('nan')
        if rel_valid:
            axial=float(np.dot(rel,hole_axis_C))
            radial=float(np.linalg.norm(rel-axial*hole_axis_C))
            tilt=float(np.arccos(np.clip(np.dot(axis,hole_axis_C),-1.,1.)))
        def age(mapping,key,valid):
            a=float(mapping.get(key,-1.))
            if not math.isfinite(a): raise ValueError('OBSERVATION_AGE_NONFINITE')
            return min(max(a,0.),1.) if valid else 1.
        ages=np.array([
            age(ob,'age_s',ob_valid),
            age(wr,'peg_age_s',peg_valid),
            age(wr,'hole_age_s',hole_valid),
            age(wr,'relative_age_s',rel_valid)
        ])
        fresh=np.array([float(bool(ob.get('fresh',False)) and ob_valid),
                        float(bool(wr.get('fresh',False)) and rel_valid)])
        # B and wrist optical are NEVER algebraically mixed.
        x=np.concatenate((qdq, ob_base/0.1, rel/0.04,tip/0.2,axis,
                          hole/0.2,hole_axis_C,np.asarray(masks,dtype=float),ages,fresh))
        if x.shape!=(ACTOR_DIM,) or not np.isfinite(x).all():
            raise ValueError('ACTOR_DIM_OR_FINITE_FAILURE')
        return ActorFeatures(x.astype(np.float32),
                             bool(fresh[1]),rel_valid,radial,tilt,ob_valid,masks)


class AcceptedTargetLatch:
    """Safe joint reference latch; never chase measured q on a zero/rejected step."""
    def __init__(self):
        self.target=None
    def reset(self, safe_q7):
        self.target=_vector(safe_q7,7,'RESET_SAFE_Q').copy()
    def accept(self, *, decision_status, q_target7=None):
        if self.target is None: raise RuntimeError('LATCH_NOT_RESET')
        if decision_status == 'JOINT_TARGET_READY':
            self.target = _vector(q_target7,7,'ACCEPTED_Q_TARGET').copy()
            return self.target.copy(),'ACCEPTED'
        return self.target.copy(),'HELD_LAST_ACCEPTED_TARGET'

# Unified Observation
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Any
from pathlib import Path
import hashlib
from fr3_insert.perception import ObliqueCalibration
from fr3_insert.perception import estimate_hole_center
from fr3_insert.perception import estimate_sidewall
import time
from fr3_insert.memory import WristNominalPriorObserver
from fr3_insert.memory import estimate_joint_memory

# Original SECOND-generation frozen Oblique detector: independent holdout 20/20.
# Source integrity is verified at startup by the refactored release manifest.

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


class RGBDObserver:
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
