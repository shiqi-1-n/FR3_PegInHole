#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二版 FR3：Oblique RGB-D 孔口中心估计（不允许依赖仿真孔位真值）。

纯函数只接受：RGB、深度、固定相机内外参、固定孔口平面高度。
与真值 manifest / 训练 / PPO / PhysX / USD / Fabric 全部解耦。

当前任务孔口轴线固定竖直、孔口平面 z=0.400 m；这是已知场景设计几何，
不表示观测了随机真值。算法返回的是已知高度平面的 2.5D/受约束三维位置，
绝不能把它描述成无需先验的完整 6DoF 孔姿态估计。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class ObliqueCalibration:
    """固定相机的标定，所有长度均为 m、像素使用 px。"""
    K: np.ndarray  # shape (3, 3)
    eye_world_m: np.ndarray  # shape (3,)
    look_at_world_m: np.ndarray  # shape (3,)；固定标称点，不能是随机真孔位
    aperture_plane_z_m: float = 0.4  # 场景名义固定孔口平面，不是每轮真值


def estimate_hole_center(
    rgb: np.ndarray, depth_m: np.ndarray, calibration: ObliqueCalibration
) -> dict[str, Any]:
    """用有颜色先验的蓝色孔座找到顶部深色孔口，估计孔口中心。

    健壮性原则：看不到完整候选/孔口时返回 INVALID，不使用真值代替。
    注意：深度在孔内测到的是更深的孔底/侧壁，不能把孔中心像素深度
    当作孔口平面深度；此处用固定孔口平面求视线交点，深度用于孔缘检查。
    """
    rgb = np.asarray(rgb)
    depth_m = np.asarray(depth_m)
    K = np.asarray(calibration.K, dtype=np.float64)
    eye = np.asarray(calibration.eye_world_m, dtype=np.float64)
    target = np.asarray(calibration.look_at_world_m, dtype=np.float64)
    fail = lambda reason: {"status": "INVALID", "reason": reason}  # noqa: E731
    if rgb.ndim != 3 or rgb.shape[2] < 3 or depth_m.shape != rgb.shape[:2]:
        return fail("INPUT_SHAPE_MISMATCH")
    if K.shape != (3, 3) or eye.shape != (3,) or target.shape != (3,):
        return fail("INVALID_CALIBRATION_SHAPE")
    if not np.isfinite(K).all() or not np.isfinite(eye).all() or not np.isfinite(target).all():
        return fail("NONFINITE_CALIBRATION")
    if float(K[0, 0]) <= 0 or float(K[1, 1]) <= 0:
        return fail("INVALID_FOCAL_LENGTH")
    H, W = depth_m.shape
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]), cv2.COLOR_RGB2HSV)
    # 蓝色区域初选：当前仿真材质/光照下的固定阈值；与 seed、孔真实位置无关。
    blue = cv2.inRange(hsv, (85, 45, 105), (111, 255, 255))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
    comps = sorted(
        (int(i) for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= 200),
        key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True,
    )
    if not comps:
        return fail("NO_BLUE_COMPONENT")
    if len(comps) > 1 and stats[comps[1], cv2.CC_STAT_AREA] >= 0.45 * stats[comps[0], cv2.CC_STAT_AREA]:
        return fail("MULTIPLE_AMBIGUOUS_BLUE_COMPONENTS")
    ci = comps[0]
    x, y, w, h, blue_area = [int(v) for v in stats[ci]]
    if x < 3 or y < 3 or x + w > W - 3 or y + h > H - 3:
        return fail("BLUE_COMPONENT_TRUNCATED_AT_FRAME")
    blue_mask = labels == ci
    # 上部约 55% 中找高饱和、较暗的圆孔内部；下部是孔座侧壁。
    top_roi = np.zeros((H, W), dtype=bool)
    top_roi[y:y + max(1, int(h * 0.55)), x:x + w] = True
    dark = (hsv[:, :, 1] > 117) & (hsv[:, :, 2] < 222) & top_roi & blue_mask
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    holes = sorted(
        (int(i) for i in range(1, n2) if int(st2[i, cv2.CC_STAT_AREA]) >= 15),
        key=lambda i: int(st2[i, cv2.CC_STAT_AREA]), reverse=True,
    )
    if not holes:
        return fail("NO_DARK_APERTURE_REGION")
    if len(holes) > 1 and st2[holes[1], cv2.CC_STAT_AREA] >= 0.45 * st2[holes[0], cv2.CC_STAT_AREA]:
        return fail("AMBIGUOUS_APERTURE_REGIONS")
    ai = holes[0]
    aperture_mask = lab2 == ai
    _, _, aw, ah, aperture_area = [int(v) for v in st2[ai]]
    if not (3 <= aw <= w * 0.65 and 2 <= ah <= h * 0.48):
        return fail("APERTURE_SHAPE_INCONSISTENT")
    yy, xx = np.nonzero(aperture_mask)
    u, v = float(xx.mean()), float(yy.mean())
    if abs(u - (x + w * 0.5)) > w * 0.23:
        return fail("APERTURE_NOT_NEAR_BLUE_TOP_CENTER")

    # 用固定 eye + 标称 look-at 重建 optical 坐标基。
    # Isaac 当前固定 Oblique 相机无 roll，使用世界 +Z 为 up。
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    nr = np.linalg.norm(right)
    if nr < 1e-5:
        return fail("CAMERA_FORWARD_PARALLEL_TO_UP")
    right /= nr
    down = -np.cross(right, forward)
    z_dir = forward + ((u - K[0, 2]) / K[0, 0]) * right + ((v - K[1, 2]) / K[1, 1]) * down
    if abs(z_dir[2]) <= 1e-7:
        return fail("RAY_PARALLEL_TO_APERTURE_PLANE")
    scale = (float(calibration.aperture_plane_z_m) - eye[2]) / z_dir[2]
    if scale <= 0:
        return fail("RAY_INTERSECTION_BEHIND_CAMERA")
    world = eye + scale * z_dir

    # 使用顶部 cyan 孔缘深度验证固定平面与 RGB 候选是否相互一致。
    # 不使用孔洞内部深度（会击中更深的壁/底）。
    ys, xs = np.indices(depth_m.shape)
    ring = (
        blue_mask & top_roi & (hsv[:, :, 1] >= 50) &
        (hsv[:, :, 1] <= 110) & (xs >= x + 0.1 * w) &
        (xs <= x + 0.9 * w) & np.isfinite(depth_m) & (depth_m > 0)
    )
    if int(ring.sum()) < 25:
        return fail("TOO_FEW_VALID_RIM_DEPTH_PIXELS")
    v_r = (ys[ring] - K[1, 2]) / K[1, 1]
    ray_z_r = forward[2] + v_r * down[2]  # right_z == 0 for fixed up camera
    predicted_optical_z = (float(calibration.aperture_plane_z_m) - eye[2]) / ray_z_r
    rim_err_mm = float(np.median(np.abs(depth_m[ring] - predicted_optical_z)) * 1000)
    if not np.isfinite(rim_err_mm) or rim_err_mm > 8.0:
        return fail("RIM_DEPTH_INCONSISTENT_WITH_NOMINAL_PLANE")
    return {
        "status": "VALID",
        "center_px": [round(u, 4), round(v, 4)],
        "center_world_m": [round(float(z), 8) for z in world],
        "blue_bbox_px_xywh": [x, y, w, h],
        "blue_area_px": blue_area,
        "aperture_area_px": aperture_area,
        "rim_depth_sample_count": int(ring.sum()),
        "rim_depth_median_abs_residual_mm": round(rim_err_mm, 4),
        "projection_model": "KNOWN_FIXED_APERTURE_Z_RAY_PLANE_INTERSECTION",
        "uses_privileged_hole_pose": False,
        "camera_pose_source": "fixed_calibrated_eye_and_nominal_look_at",
    }
