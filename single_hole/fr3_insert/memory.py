"""FR3 memory: final E inference implementation."""
from __future__ import annotations

# Geometry Memory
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

# Robust Geometry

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

# Wrist Memory Observation
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
from pathlib import Path
from typing import Any


_BASELINE = Path(__file__).resolve().parent / 'rgbd_primitives.py'
_BASELINE_SHA256 = '4ffe84d3ea70483e2fcba07bb08c7fc9b3c289cdf635b7ca98cce2c1a9880765'
if hashlib.sha256(_BASELINE.read_bytes()).hexdigest() != _BASELINE_SHA256:
    raise RuntimeError('FROZEN_WRIST_BASELINE_SHA256_MISMATCH')
from fr3_insert import rgbd_primitives as _geo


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

# Joint Memory
#!/usr/bin/env python3
# -*- coding: utf-8 -*-


_GEO_SHA = '4ffe84d3ea70483e2fcba07bb08c7fc9b3c289cdf635b7ca98cce2c1a9880765'
_base = Path(__file__).resolve().parent / 'rgbd_primitives.py'
if hashlib.sha256(_base.read_bytes()).hexdigest() != _GEO_SHA:
    raise RuntimeError('FROZEN_BASELINE_SOURCE_CHANGED_STOP')
DEPTH_VALID_MIN_M = _geo.DEPTH_VALID_MIN_M
DEPTH_VALID_MAX_M = _geo.DEPTH_VALID_MAX_M
PEG_RADIUS_NOMINAL_M = _geo.PEG_RADIUS_NOMINAL_M
_largest_component = _geo._largest_component
_unproject = _geo._unproject
_fit_cylinder = _geo._fit_cylinder
_fit_plane = _geo._fit_plane
_opening_from_bright_mask = _geo._opening_from_bright_mask
_refine_opening_with_depth = _geo._refine_opening_with_depth
_pixel_plane_intersection = _geo._pixel_plane_intersection

def estimate_joint_memory(*, rgb, depth_m, intrinsics_3x3_px, camera_healthy):
    """Return legacy CANDIDATE_3D_GEOMETRY or fail-closed rejection.

    Data in Wrist OpenCV optical coordinates, metre/radian conversion is
    performed by consumers. Does not write files or modify sensor arrays.
    """
    if not bool(camera_healthy):
        raise ValueError('CAMERA_HEALTH_FAILED')
    rgb = np.asarray(rgb)
    d = np.asarray(depth_m)
    K = np.asarray(intrinsics_3x3_px, dtype=np.float64)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3
            or d.ndim != 2 or d.shape != rgb.shape[:2]
            or K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) < 10):
        raise ValueError('INPUT_SHAPE_OR_INTRINSICS_INVALID')
    d = d.astype(np.float64, copy=False)
    # BEGIN frozen baseline geometry body (only input loader removed)
    valid = np.isfinite(d) & (d >= DEPTH_VALID_MIN_M) & (d < DEPTH_VALID_MAX_M)
    R, G, B = [rgb[:,:,i].astype(np.int16) for i in range(3)]
    # 工程固定外观候选；不对策略输入使用任何完美分割 ID。
    yellow = (R>160)&(G>130)&(G-B>40)&(R-B>55)&(R-G>3)
    blue = (B-R>30)&(G-R>30)&(G>120)&(B>150)
    bright = blue & (R>103)&(G>180)&(B>205)
    yellow = _largest_component(yellow, 800)
    bright = _largest_component(bright, 1200)
    if np.mean(valid[yellow]) < 0.95 or np.mean(valid[bright]) < 0.95:
        raise ValueError("LOCAL_DEPTH_INVALID")
    xyz = _unproject(d, K)
    peg_points, top_points = xyz[yellow & valid], xyz[bright & valid]

    # FR3_PEG_DEPTH_OUTLIER_GATE_V1：在圆柱 PCA / 最小二乘之前过滤孤立深度点。
    # 只使用黄色掩膜对应的 RGB-D 深度；不读取真实棒尖/安装偏差/孔位等真值。
    # 当前棒体长 40 mm、直径 20 mm：可见圆柱表面在光轴方向的整体
    # 深度跨度受几何尺寸约束，超过主体深度 60 mm 的点高度可疑。
    peg_raw_points = int(len(peg_points))
    if peg_raw_points < 800:
        raise ValueError('PEG_TOO_FEW_DEPTH_POINTS_BEFORE_GATE')
    peg_z = peg_points[:, 2]
    peg_z_median = float(np.median(peg_z))
    peg_z_mad = float(np.median(np.abs(peg_z - peg_z_median)))
    # MAD -> 稳健标准差；容差在 +/-25 mm 与 +/-60 mm 之间，单位 m。
    peg_depth_gate_m = float(min(0.060, max(0.025, 8.0 * 1.4826 * peg_z_mad)))
    peg_depth_keep = np.abs(peg_z - peg_z_median) <= peg_depth_gate_m
    peg_removed_depth_outliers = int(np.count_nonzero(~peg_depth_keep))
    if int(np.count_nonzero(peg_depth_keep)) < 800 or float(np.mean(peg_depth_keep)) < 0.90:
        # 深度污染过多时继续拒绝，不能靠丢弃大量观测伪造成功。
        raise ValueError('PEG_DEPTH_CONTAMINATION_EXCESSIVE')
    peg_points = peg_points[peg_depth_keep]

    axis, centerline, radius, cyl_p90 = _fit_cylinder(peg_points)
    plane_ctr, normal, plane_rms, plane_p95, inliers = _fit_plane(top_points)
    if float(np.dot(normal, plane_ctr-centerline)) < 0:
        normal = -normal
    if float(np.dot(axis, normal)) < 0:
        axis = -axis
    # 圆柱远端必须靠近平面：以表面点在轴方向上的 99.7% 分位定位端面。
    # 这是粗略代理值，半遮挡、表面高光会导致偏差，不能视为真实中心。
    ts = (peg_points-centerline)@axis
    t_tip = float(np.percentile(ts, 99.7))
    tip_proxy = centerline + t_tip*axis
    # 原 RGB 椭圆圆心保留为 baseline，不直接当作孔口物理圆心。
    initial_pixel_center, contour, ellipse, bottom_partial = _opening_from_bright_mask(bright)
    # RGB-D 顶面点/孔内下凹点 + 已知 23 mm 内径：估计真实孔口的圆盘中心。
    pixel_center, rim_refine = _refine_opening_with_depth(
        initial_pixel_center, K, xyz, valid, blue, plane_ctr, normal,
    )
    if bottom_partial:
        # 对底部裁切的孔口要求更严格的深度证据；绝不无条件放宽检测。
        if (rim_refine['refined_balanced_loss'] > 0.020
                or rim_refine['recessed_pixels'] < 800
                or rim_refine['plane_pixels'] < 1500
                or pixel_center[1] > valid.shape[0] - 16):
            raise ValueError('HOLE_OPENING_PARTIAL_DEPTH_EVIDENCE_WEAK')
    hole_ctr = _pixel_plane_intersection(*pixel_center, K, plane_ctr, normal)
    # 离线核对孔径：将 RGB 内圈轮廓通过已估计平面逐点反投影，再求平面直径。
    sampled = contour[::max(1, len(contour)//100), 0, :]
    circle_pts = np.stack([_pixel_plane_intersection(float(u), float(v), K, plane_ctr, normal)
                           for u, v in sampled])
    dia = 2.0*float(np.median(np.linalg.norm(circle_pts-hole_ctr, axis=1)))
    if bottom_partial and not (0.020 <= dia <= 0.026):
        # 标称内径 23 mm；裁切的轮廓若与物理尺寸矛盾则拒绝。
        raise ValueError('HOLE_OPENING_PARTIAL_DIAMETER_INCONSISTENT')
    disp = hole_ctr-tip_proxy
    axial_gap = float(np.dot(disp, normal))
    lateral = disp - axial_gap*normal
    radial = float(np.linalg.norm(lateral))
    angle_deg = float(np.degrees(np.arccos(np.clip(np.dot(axis, normal), -1, 1))))
    ys, xs = np.where(yellow)
    flags=[]
    # 检测器只作为图像几何质量筛选，阈值均是启动阶段的保守候选。
    if abs(radius-PEG_RADIUS_NOMINAL_M) > 0.0025:
        flags.append('PEG_RADIUS_MISMATCH')
    if cyl_p90 > 0.0015:
        flags.append('PEG_CYLINDER_FIT_RESIDUAL_HIGH')
    if plane_p95 > 0.001:
        flags.append('HOLE_TOP_PLANE_RESIDUAL_HIGH')
    if not 0.016 <= dia <= 0.030:
        flags.append('HOLE_OPENING_DIAMETER_IMPLAUSIBLE')
    if not 0.001 <= axial_gap <= 0.1:
        flags.append('AXIAL_GAP_IMPLAUSIBLE')
    if np.any(xs==0) or np.any(xs==rgb.shape[1]-1):
        flags.append('PEG_SIDE_CROPPED')
    # 顶部截断只降低可靠性，并非否决底端及部分轴观测。
    notes=[]
    if bottom_partial:
        notes.append('HOLE_OPENING_BOTTOM_PARTIAL_DEPTH_VALIDATED_DIAGNOSTIC_ONLY')
    if np.any(ys==0):
        notes.append('PEG_TOP_CROPPED_AXIS_ESTIMATE_LOWER_CONFIDENCE')
    if np.any(np.where(bright)[0]==rgb.shape[0]-1):
        notes.append('BLUE_BASE_BOTTOM_CROPPED_OPENING_CONTOUR_STILL_CHECKED')
    data = {
        'status':'CANDIDATE_3D_GEOMETRY' if not flags else 'REJECTED',
        'rejection_reasons':flags,
        'notes':notes,
        'frame':'wrist_optical_cv_xright_ydown_zforward',
        'length_unit':'m', 'angle_unit':'deg',
        'peg': {
            'axis_toward_hole_unit':axis.tolist(), 'tip_center_proxy_xyz_m':tip_proxy.tolist(),
            'surface_fit_radius_m':radius, 'cylinder_residual_p90_m':cyl_p90,
            'visible_points':int(len(peg_points)), 'color_mask_top_cropped':bool(np.any(ys==0)),
            'raw_visible_points_before_depth_gate':peg_raw_points,
            'depth_outliers_removed':peg_removed_depth_outliers,
            'depth_gate_m':peg_depth_gate_m,
        },
        'hole': {
            'opening_center_xyz_m':hole_ctr.tolist(),
            'opening_center_uv_px':list(pixel_center),
            'opening_center_uv_px_before_depth_rim_fit':list(initial_pixel_center),
            'depth_rim_circle_fit':rim_refine,
            'opening_contour_ellipse_uv':list(ellipse),
            'opening_bottom_cropped':bool(bottom_partial),
            'opening_approx_diameter_m':dia,
            'top_plane_normal_toward_hole_unit':normal.tolist(),
            'top_plane_rms_residual_m':plane_rms, 'top_plane_p95_residual_m':plane_p95,
            'top_plane_inliers':inliers, 'bright_top_depth_valid_fraction':float(np.mean(valid[bright])),
        },
        'relative': {
            'hole_minus_peg_tip_xyz_m':disp.tolist(),
            'radial_offset_m':radial, 'axial_gap_m':axial_gap,
            'peg_to_hole_axis_tilt_deg':angle_deg,
        },
        'information_boundary': {
            'observation_inputs':['wrist_rgb.png','wrist_depth_m.npy','wrist_intrinsics_3x3_px','camera_health_only'],
            'uses_oracle_truth':False, 'uses_mount_offset_label':False,
            'uses_sim_world_poses':False, 'uses_sim_object_segmentation':False,
            'not_policy_training_or_success_claim':True,
        },
    }
    # END frozen geometry body; annotated PNG construction omitted
    return data

# Nominal Wrist Axis Prior
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Any, Callable



_FIXED_MOUNT_SRC = Path(__file__).resolve().parent / 'wrist_mount.py'
_FIXED_MOUNT_SHA = '026180d52122950e143ae3ac9c5c0496afcdc38f601f87aa27f4414f24546a5e'
if hashlib.sha256(_FIXED_MOUNT_SRC.read_bytes()).hexdigest() != _FIXED_MOUNT_SHA:
    raise RuntimeError('SECOND_GEN_WRIST_MOUNT_SHA256_MISMATCH')
from fr3_insert import wrist_mount as _mod

# Confirmed fixed robot model convention in V2 scene_preview + mount logs.
# Source is the pre-simulation *nominal* robot, NOT the randomized ToolMount.
NOMINAL_DOWN_LINK8 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
WRIST_PRESET = 'compact_up20'
HOLE_AXIS_INTO_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _unit3(v: Any, name: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(name + '_INVALID_SHAPE_OR_NONFINITE')
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        raise ValueError(name + '_ZERO')
    return a / n


def quat_to_rotation_wxyz(q: Any) -> np.ndarray:
    a = np.asarray(q, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError('CAMERA_MOUNT_QUAT_INVALID')
    norm = float(np.linalg.norm(a))
    if norm < 1e-9:
        raise ValueError('CAMERA_MOUNT_QUAT_ZERO')
    w, x, y, z = a / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ], dtype=np.float64)


def _validate_rotation(R: Any) -> np.ndarray:
    a = np.asarray(R, dtype=np.float64)
    if (a.shape != (3, 3) or not np.isfinite(a).all() or
            not np.allclose(a.T @ a, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(a), 1, atol=1e-5)):
        raise ValueError('FK_LINK8_ROTATION_NOT_SO3')
    return a


class StaticWristMount:
    """Deterministic fixed V2 mount: no dynamic pose or episode inputs."""
    def __init__(self):
        self.cfg = _mod.side_wrist_mount(tuple(NOMINAL_DOWN_LINK8), WRIST_PRESET)
        if (self.cfg.get('source') != 'static_robot_usd_nominal_geometry_no_episode_truth' or
                self.cfg.get('preset') != WRIST_PRESET):
            raise RuntimeError('MOUNT_PROVENANCE_OR_PRESET_INVALID')
        # GL camera uses +x right, +y up, -z forward. CV camera uses +x right,
        # +y down, +z forward. R_L8_CV = R_L8_GL @ diag(1,-1,-1).
        R_l8_gl = quat_to_rotation_wxyz(self.cfg['local_rot_wxyz'])
        self.R_link8_cv = R_l8_gl @ np.diag([1.0, -1.0, -1.0])
        self.peg_prior_cv = _unit3(self.R_link8_cv.T @ NOMINAL_DOWN_LINK8,
                                   'PEG_NOMINAL_AXIS')

    def hole_prior_from_joint_fk(self, q_arm_rad: Any,
                                 nominal_link8_rotation_from_q: Callable[[np.ndarray], Any]
                                 ) -> np.ndarray:
        """World-down -> wrist-CV. FK callback MUST be audited and based on q only.

        NEVER pass an Articulation body pose, Physics state, camera pose or
        any real-time link8 world quaternion.  This method cannot validate the
        callback's internals: production integration MUST whitelist its source.
        """
        q = np.asarray(q_arm_rad, dtype=np.float64)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('ENCODER_ARM_Q_INVALID')
        if not callable(nominal_link8_rotation_from_q):
            raise ValueError('NOMINAL_FK_PROVIDER_MISSING')
        R_w_l8 = _validate_rotation(nominal_link8_rotation_from_q(q.copy()))
        R_w_cv = R_w_l8 @ self.R_link8_cv
        return _unit3(R_w_cv.T @ HOLE_AXIS_INTO_WORLD, 'FIXED_WORLD_HOLE_AXIS')


class WristNominalPriorObserver:
    """V0.2 observer with guaranteed legal static peg axis prior.

    Hole axis is unavailable unless an explicitly supplied, audited q-only FK
    provider exists.  It must be called with actual encoder q, NOT true body pose.
    """
    def __init__(self, *, nominal_link8_rotation_from_q=None,
                 audited_fk_provenance: str | None = None):
        self.mount = StaticWristMount()
        self.inner = WristMemoryObserver()
        self._fk = nominal_link8_rotation_from_q
        self._fk_provenance = audited_fk_provenance
        if self._fk is not None and self._fk_provenance != 'audited_nominal_fr3_fk_from_encoder_q':
            raise ValueError('UNVERIFIED_FK_PROVENANCE_STOP')

    def reset(self):
        self.inner.reset()

    def observe(self, *, rgb, depth_m, intrinsics_3x3_px, camera_healthy,
                frame_counter, step, q_arm_rad=None) -> dict:
        hole_prior = None
        hole_prior_reason = 'NOMINAL_FR3_FK_NOT_CONNECTED'
        if self._fk is not None:
            try:
                hole_prior = self.mount.hole_prior_from_joint_fk(q_arm_rad, self._fk)
                hole_prior_reason = None
            except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
                hole_prior_reason = type(exc).__name__ + ': ' + str(exc)
        out = self.inner.observe(
            rgb=rgb, depth_m=depth_m, intrinsics_3x3_px=intrinsics_3x3_px,
            camera_healthy=camera_healthy, frame_counter=frame_counter, step=step,
            peg_axis_into_hole_prior_cw=self.mount.peg_prior_cv,
            hole_axis_into_hole_prior_cw=hole_prior)
        out['nominal_prior_audit'] = {
            'peg_prior_cv': self.mount.peg_prior_cv.tolist(),
            'peg_source': 'fixed_v2_nominal_link8_down_and_rigid_camera_mount',
            'hole_prior_cv': hole_prior.tolist() if hole_prior is not None else None,
            'hole_source': ('audited_encoder_q_nominal_fr3_fk_world_down' if hole_prior is not None
                            else 'UNAVAILABLE'),
            'hole_prior_reason': hole_prior_reason,
            'no_physx_or_camera_world_pose_queries': True,
            'camera_gl_to_cv_applied': True,
        }
        return out
