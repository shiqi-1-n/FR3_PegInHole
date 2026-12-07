#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-memory wrist RGB-D geometric primitives, optical coordinates in metres.

The original offline estimator and image-file CLI are archived separately.
Numerical fitting routines are retained; RGB auxiliary masks may be used by callers.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

PEG_RADIUS_NOMINAL_M = 0.010  # 20 mm 直径：仅用作无真值的标称几何质量核对
DEPTH_VALID_MIN_M = 0.05
DEPTH_VALID_MAX_M = 2.0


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
