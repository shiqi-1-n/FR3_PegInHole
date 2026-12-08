#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure memory adaptation of FROZEN second-gen joint peg-hole geometry.

Source: baseline/offline_rgbd_geometry.py, lines 304-434 (1-based),
verbatim geometry body. Replaces ONLY frame_dir disk I/O and drawing.
No true peg/hole/mount pose, seed, PhysX, camera world pose, or USD/Fabric.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import wrist_memory_observation as _w

_GEO_SHA = '908f5f007893db075fe7087ca88598c28c57ca1260fe565a26961d5db2776dae'
_base = Path(__file__).resolve().parent / 'baseline' / 'offline_rgbd_geometry.py'
if hashlib.sha256(_base.read_bytes()).hexdigest() != _GEO_SHA:
    raise RuntimeError('FROZEN_BASELINE_SOURCE_CHANGED_STOP')
_geo = _w._geo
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
