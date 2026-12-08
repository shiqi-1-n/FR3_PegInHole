#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FR3 手腕 RGB-D 的棒—孔三维几何基线：离线、只读、无真值输入。

输入 (严格白名单): wrist_rgb.png, wrist_depth_m.npy,
  report.json -> cameras.wrist.intrinsics_3x3_px、分辨率、相机健康状态。
不使用 report.json 里的 seed、mount_obs_offset_mm、reference_joint_rad、
  contains_oracle_truth、USD/PhysX 真值和其他相机的位姿数据。

输出均在 Wrist **光学坐标系**：X 向图像右、Y 向图像下、Z 沿光轴向前，单位 m。
Isaac depth="distance_to_image_plane" 是光学 Z 值，反投影时不能当欧氏射线长度。

本程序的结果仅限工程诊断。当前颜色阈值依赖黄色棒体与青蓝色孔座，
圆柱/孔缘拟合没有跨随机 seed、姿态、倾角的毫米级精度认证；任何几何
质量不足时输出 REJECTED，不将缺失估计用默认常数或仿真真值填补。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

PEG_RADIUS_NOMINAL_M = 0.010  # 20 mm 直径：仅用作无真值的标称几何质量核对
DEPTH_VALID_MIN_M = 0.05
DEPTH_VALID_MAX_M = 2.0


def _json_float(a):
    if isinstance(a, (np.floating, np.integer)):
        return a.item()
    if isinstance(a, np.ndarray):
        return a.tolist()
    raise TypeError(str(type(a)))


def _normalize(vec):
    x = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(x))
    if norm < 1e-10 or not np.isfinite(norm):
        raise ValueError("INVALID_NORMAL")
    return x / norm


def _largest_component(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        raise ValueError("COLOR_COMPONENT_NOT_FOUND")
    index = max(range(1, n), key=lambda k: int(stats[k, cv2.CC_STAT_AREA]))
    if int(stats[index, cv2.CC_STAT_AREA]) < min_area:
        raise ValueError("COLOR_COMPONENT_TOO_SMALL")
    return labels == index


def _unproject(depth_m: np.ndarray, K: np.ndarray):
    # depth 是图像平面深度 z，不是沿射线的长度。先替换 inf 防止出现 inf*0。
    h, w = depth_m.shape
    v, u = np.indices((h, w), dtype=np.float64)
    z = np.where(np.isfinite(depth_m), depth_m, 0.0)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack((x, y, z), axis=-1)


def _fit_plane(points: np.ndarray):
    # 先用 PCA 估计青蓝色孔座顶面，再剔除离群点重复两次。
    p = points.copy()
    for _ in range(4):
        center = np.median(p, axis=0)
        eigvals, eigvecs = np.linalg.eigh(np.cov((p - center).T))
        n = _normalize(eigvecs[:, 0])
        residual = np.abs((points - center) @ n)
        cutoff = max(0.00045, float(np.percentile(residual, 75)) * 2.5)
        inlier = residual < cutoff
        if inlier.sum() < 1200:
            raise ValueError("HOLE_TOP_PLANE_TOO_FEW_INLIERS")
        p = points[inlier]
    center = p.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov((p - center).T))
    n = _normalize(vecs[:, 0])
    r = np.abs((p - center) @ n)
    return center, n, float(np.sqrt(np.mean(r*r))), float(np.percentile(r, 95)), int(len(p))


def _fit_cylinder(points: np.ndarray):
    """圆柱初筛：PCA 得轴、投影横截面最小二乘拟圆。

    截断/只见半边表面会产生系统偏差；该拟合不具备可宣称的亚毫米精度。
    圆柱轴和圆心线的候选将附带半径残差，不能用作最终控制的唯一依据。
    """
    center = points.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov((points - center).T))
    axis = _normalize(vecs[:, -1])
    # e1=e_x 在轴法平面上的投影；e2 与 e1、axis 构成右手组。
    e1 = np.array([1.0, 0.0, 0.0])
    e1 -= np.dot(e1, axis) * axis
    if np.linalg.norm(e1) < 1e-5:
        e1 = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
    e1 = _normalize(e1)
    e2 = _normalize(np.cross(axis, e1))
    q = np.column_stack(((points-center) @ e1, (points-center) @ e2))
    # 二维代数圆拟合 (x-a)^2+(y-b)^2=r^2。
    mat = np.column_stack((2.0*q, np.ones(len(q))))
    abw, *_ = np.linalg.lstsq(mat, np.sum(q*q, axis=1), rcond=None)
    radius2 = float(abw[2] + np.dot(abw[:2], abw[:2]))
    if radius2 <= 0:
        raise ValueError("PEG_CYLINDER_NEGATIVE_RADIUS")
    radius = math.sqrt(radius2)
    radial_dist = np.linalg.norm(q-abw[:2], axis=1)
    centerline = center + abw[0]*e1 + abw[1]*e2
    return axis, centerline, radius, float(np.percentile(np.abs(radial_dist-radius), 90))


def _opening_from_bright_mask(bright):
    """FR3_HOLE_BOTTOM_PARTIAL_DEPTH_FALLBACK_V1：完整轮廓优先、底部轻裁切兜底。

    仅使用 RGB 亮青蓝色区域的嵌套暗孔轮廓；不允许左/上/右裁切。
    底部候选不因 fitEllipse 而直接被认可，后续还必须通过孔缘 RGB-D
    盘面约束（深度错分率、孔径、观测点数），否则依然 REJECTED。
    如果多个候选同时触边，视为歧义，拒绝盲选。
    """
    u8 = bright.astype(np.uint8) * 255
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(u8, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise ValueError('HOLE_OPENING_NOT_FOUND')
    h, w = bright.shape
    complete, bottom_partial = [], []
    for i, cont in enumerate(contours):
        if hierarchy[0, i, 3] < 0 or len(cont) < 5:
            continue  # 必须是孔座内部暗孔，不能取背景/独立暗斑
        area = float(cv2.contourArea(cont))
        x, y, bw, bh = cv2.boundingRect(cont)
        if not (100 <= area <= 7000 and bw >= 12 and bh >= 8):
            continue
        if x <= 2 or y <= 2 or x + bw >= w - 2:
            continue  # 左、上、右边缘仍严格拒绝
        if y + bh >= h - 2:
            # 只对足够大的底部局部孔口保留候选，后续由深度重新拟圆。
            if area >= 1000 and bw >= 35 and bh >= 30:
                bottom_partial.append((area, cont))
            continue
        complete.append((area, cont))
    is_bottom_partial = False
    if complete:
        _, best = max(complete, key=lambda item: item[0])
    elif len(bottom_partial) == 1:
        _, best = bottom_partial[0]
        is_bottom_partial = True
    else:
        raise ValueError('HOLE_OPENING_NOT_CLOSED_OR_CROPPED')
    (u, v), axes, deg = cv2.fitEllipse(best)
    # 只放行孔心距下边界仍有 >= 16 px 的轻度裁切；严重裁切无法保证定位。
    if is_bottom_partial and v > h - 16:
        raise ValueError('HOLE_OPENING_BOTTOM_CROP_TOO_SEVERE')
    return ((float(u), float(v)), best,
            (float(axes[0]), float(axes[1]), float(deg)), is_bottom_partial)


def _pixel_plane_intersection(u, v, K, plane_center, plane_normal):
    ray = np.array([(u - K[0, 2])/K[0, 0], (v - K[1, 2])/K[1, 1], 1.0])
    denom = float(np.dot(plane_normal, ray))
    if abs(denom) < 0.05:
        raise ValueError("HOLE_RAY_NEAR_PARALLEL_TO_PLANE")
    depth = float(np.dot(plane_normal, plane_center) / denom)
    if not (DEPTH_VALID_MIN_M < depth < DEPTH_VALID_MAX_M):
        raise ValueError("HOLE_RAY_PLANE_INTERSECTION_OUTSIDE_VIEW")
    return ray*depth


def _refine_opening_with_depth(initial_uv, K, xyz, valid, blue, plane_ctr, normal):
    """FR3_HOLE_RIM_DEPTH_CIRCLE_V1：仅基于 RGB-D 和已知孔径拟合孔口中心。

    为什么不用暗孔轮廓的椭圆中心？
    透视视角下能看到孔的内壁，暗孔轮廓混入了低于顶面的像素，
    将其中心直接投射到孔口顶面会产生持续的偏移。

    核心判据：
    - ``outside``: 青蓝色像素 3D 点到孔口顶面的有向距离绝对值 < 0.2 mm；
      代表可见的实体顶面，应该位于 11.5 mm 圆盘外。
    - ``inside``: 青蓝色像素 3D 点沿孔内方向低于顶面 > 0.5 mm；
      代表看见孔内壁/底部，像素射线与顶面的交点应落在圆盘内。
    - 对 RGB 椭圆圆心附近有限范围进行 2D 网格搜索，使两类错分率最小。

    这是已知物理尺寸约束，而不是利用真值标签做事后偏差修正。
    所有判据只使用本帧 wrist RGB、深度、内参和当前拟合的蓝色顶面。
    """
    HOLE_RADIUS_M = 0.0115  # 老师指定孔径 23 mm；固定物理尺寸，不是场景真值
    MIN_INSIDE_PIXELS = 350
    MIN_OUTSIDE_PIXELS = 1500
    MAX_BALANCED_LOSS = 0.055

    h, w = valid.shape
    u0, v0 = map(float, initial_uv)
    x0 = max(0, int(np.floor(u0)) - 67)
    x1 = min(w, int(np.floor(u0)) + 69)
    y0 = max(0, int(np.floor(v0)) - 50)
    y1 = min(h, int(np.floor(v0)) + 52)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    valid_roi = valid[y0:y1, x0:x1] & blue[y0:y1, x0:x1]
    point_roi = xyz[y0:y1, x0:x1]

    # normal 已由现有估计器朝向孔内；signed > 0 对应落在孔顶面之下。
    signed = np.einsum('ijk,k->ij', point_roi - plane_ctr, normal)
    inside = valid_roi & (signed > 0.0005)
    outside = valid_roi & (np.abs(signed) < 0.0002)
    ni, no = int(inside.sum()), int(outside.sum())
    if ni < MIN_INSIDE_PIXELS or no < MIN_OUTSIDE_PIXELS:
        raise ValueError(
            f'HOLE_RIM_DEPTH_LABELS_INSUFFICIENT: inside={ni}, outside={no}'
        )

    # 像素射线穿过顶面时的 3D 交点；圆心、半径始终在同一孔口平面中比较。
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ray_x = (xx - cx) / fx
    ray_y = (yy - cy) / fy
    denominator = normal[0] * ray_x + normal[1] * ray_y + normal[2]
    if not np.isfinite(denominator).all() or np.min(np.abs(denominator)) < 0.05:
        raise ValueError('HOLE_RIM_RAY_NEAR_PARALLEL')
    scale = float(np.dot(normal, plane_ctr)) / denominator
    px = (scale * ray_x).astype(np.float64)
    py = (scale * ray_y).astype(np.float64)
    pz = scale.astype(np.float64)

    # 只对有明确信号的像素求错分率，避免大片背景或阴影控制圆心。
    px_i, py_i, pz_i = px[inside], py[inside], pz[inside]
    px_o, py_o, pz_o = px[outside], py[outside], pz[outside]
    radius_sq = HOLE_RADIUS_M ** 2

    def objective(uv):
        # 用已有安全的射线-平面交点实现，不读取任何 oracle 几何。
        center = _pixel_plane_intersection(float(uv[0]), float(uv[1]), K, plane_ctr, normal)
        cx0, cy0, cz0 = (float(v) for v in center)
        in_pred = ((px_i - cx0)**2 + (py_i - cy0)**2 + (pz_i - cz0)**2) < radius_sq
        out_pred = ((px_o - cx0)**2 + (py_o - cy0)**2 + (pz_o - cz0)**2) < radius_sq
        # balanced loss: 防止大量顶面像素压倒真正的孔内观测。
        return float(out_pred.mean() + (1.0 - in_pred.mean()))

    original_loss = objective((u0, v0))
    best_uv = np.array([u0, v0], dtype=np.float64)
    best_loss = original_loss

    # 只围绕已有椭圆圆心搜索，避免跨孔/邻近颜色物体产生另一个候选。
    for du in np.arange(-5.0, 5.00001, 0.5):
        for dv in np.arange(-7.0, 7.00001, 0.5):
            uv = np.array([u0 + du, v0 + dv], dtype=np.float64)
            loss = objective(uv)
            if loss < best_loss:
                best_uv, best_loss = uv, loss
    coarse_uv = best_uv.copy()
    for du in np.arange(-0.5, 0.50001, 0.1):
        for dv in np.arange(-0.5, 0.50001, 0.1):
            uv = coarse_uv + np.array([du, dv], dtype=np.float64)
            loss = objective(uv)
            if loss < best_loss:
                best_uv, best_loss = uv, loss

    if best_loss > MAX_BALANCED_LOSS:
        raise ValueError(
            f'HOLE_RIM_DEPTH_CIRCLE_INCONSISTENT: balanced_loss={best_loss:.4f}'
        )
    if abs(best_uv[0] - u0) > 5.5 or abs(best_uv[1] - v0) > 7.5:
        raise ValueError('HOLE_RIM_CENTER_OUTSIDE_LOCAL_SEARCH')

    details = {
        'method': 'known_radius_23mm_plane_vs_recessed_depth_mask',
        'uses_oracle_truth': False,
        'nominal_hole_radius_m': HOLE_RADIUS_M,
        'plane_pixels': no,
        'recessed_pixels': ni,
        'baseline_balanced_loss': original_loss,
        'refined_balanced_loss': best_loss,
        'uv_shift_from_ellipse_px': (best_uv - np.array([u0, v0])).tolist(),
        'further_validation_required': True,
    }
    return (float(best_uv[0]), float(best_uv[1])), details


def estimate(frame_dir: Path):
    # report.json 只读取相机内参和健康字段，绝不读取 mount_obs_offset_mm 或 seed。
    report = json.loads((frame_dir/'report.json').read_text(encoding='utf-8'))
    c = report['cameras']['wrist']
    K = np.array(c['intrinsics_3x3_px'], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0,0], K[1,1]) < 10:
        raise ValueError("CAMERA_INTRINSICS_INVALID")
    if not bool(c.get('healthy', False)):
        raise ValueError("CAMERA_HEALTH_FAILED")
    if c.get('wrist_mount_preset') != 'compact_up30':
        raise ValueError("UNEXPECTED_CAMERA_PRESET_NEED_SEPARATE_VALIDATION")
    bgr = cv2.imread(str(frame_dir/'wrist_rgb.png'), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('RGB_IMAGE_MISSING')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    d = np.load(frame_dir/'wrist_depth_m.npy', allow_pickle=False)
    if d.ndim == 3 and d.shape[2] == 1:
        d = d[:,:,0]
    if d.shape != rgb.shape[:2]:
        raise ValueError("RGBD_SIZE_MISMATCH")
    if (int(c['height_px']), int(c['width_px'])) != d.shape:
        raise ValueError("RGBD_CALIBRATION_SIZE_MISMATCH")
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
    annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.drawContours(annotated,[contour],-1,(0,0,255),1)
    u,v=map(lambda x:int(round(x)),pixel_center)
    cv2.drawMarker(annotated,(u,v),(0,0,255),cv2.MARKER_CROSS,15,1)
    yu,yv=int(np.median(xs[ys>=max(ys.max()-4,0)])),int(ys.max())
    cv2.drawMarker(annotated,(yu,yv),(25,180,0),cv2.MARKER_CROSS,10,1)
    cv2.putText(annotated,f"gap {axial_gap*1e3:.1f}mm  radial {radial*1e3:.1f}mm",(6,16),
                cv2.FONT_HERSHEY_SIMPLEX,0.36,(5,0,190),1)
    return data,annotated


def main():
    pa=argparse.ArgumentParser(description='离线 RGB-D 三维几何候选；不需要 Isaac Sim')
    pa.add_argument('--run-dir',type=Path,required=True,
                    help='含 minus_x/zero/plus_x 或 minus_y/zero/plus_y 的现有实验目录')
    pa.add_argument('--output-dir',type=Path,default=None)
    args=pa.parse_args()
    src=args.run_dir.resolve()
    if not src.is_dir():
        raise SystemExit('RUN_DIR_NOT_FOUND: '+str(src))
    out=args.output_dir or src/'offline_rgbd_3d'
    out.mkdir(parents=True,exist_ok=True)
    names=['minus_x','zero','plus_x','minus_y','plus_y','xm_ym','xm_yp','xp_ym','xp_yp']
    cases=[name for name in names if (src/name/'report.json').is_file()]
    if not cases:
        raise SystemExit('NO_CASES_FOUND: '+str(src))
    summary=[]
    for name in cases:
        dest=out/name
        dest.mkdir(parents=True,exist_ok=True)
        try:
            obj,vis=estimate(src/name)
            cv2.imwrite(str(dest/'annotated.png'),vis)
        except Exception as exc:
            obj={'status':'REJECTED','rejection_reasons':[f'{type(exc).__name__}: {exc}'],
                 'information_boundary':{'uses_oracle_truth':False,'not_policy_training_or_success_claim':True}}
        obj['case_name_for_file_matching_only']=name
        (dest/'geometry.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=_json_float),encoding='utf-8')
        summary.append({'case':name,'status':obj['status'],'reasons':obj['rejection_reasons'],
                        'relative':obj.get('relative')})
        print('[FR3_3D_CASE] '+json.dumps(summary[-1],ensure_ascii=False),flush=True)
    res={'mode':'offline_candidate_not_policy','samples':summary,
         'candidate_count':sum(x['status']=='CANDIDATE_3D_GEOMETRY' for x in summary),
         'total_count':len(summary),'never_trains_on_oracle':True,
         'not_3d_accuracy_certificate':True}
    (out/'summary.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[FR3_3D_SUMMARY] '+json.dumps({'candidate_count':res['candidate_count'],
          'total_count':res['total_count'],'output':str(out)},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
