#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立、只读、以深度为唯一传感器输入的 FR3 棒体几何候选。

严格边界
  输入: 本帧 Wrist 光学 Z 深度(m), 标定K, 外部校验过的健康/新鲜布尔量。
  不接受 RGB、hole_world、mount_xyz/tilt、随机seed、相机真值位姿、PhysX 或 oracle。
  输出: 相机光学坐标系下的 *可见圆柱表面* 拟合，绝不宣称真棒尖已测得。

算法: 依靠原始深度相邻像素三维连贯性分割独立表面，再在每个连通域拟合
圆柱。标称 20mm 直径仅是任务固定几何，绝非本回合棒安装位姿真值。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np


@dataclass(frozen=True)
class PegSettings:
    depth_min_m: float = 0.05
    depth_max_m: float = 1.5
    smooth_neighbor_max_delta_m: float = 0.0025
    min_surface_px: int = 600
    max_surface_px: int = 20000
    cylinder_radius_min_m: float = 0.0080
    cylinder_radius_max_m: float = 0.0120
    cylinder_p90_max_m: float = 0.0012
    min_visible_axis_span_m: float = 0.012
    min_nominal_axis_abs_dot: float = 0.92
    # 仅在几何可靠的侧壁主体周围恢复最多 3 像素的缺失边缘。
    # 3px 对应初始边界滤波所使用的最远像素步长；不使用真值设定。
    edge_recovery_max_px: int = 3
    edge_recovery_radial_floor_m: float = 0.00045
    edge_recovery_p90_multiplier: float = 2.5
    edge_recovery_radial_ceiling_m: float = 0.00080
    edge_recovery_max_added_ratio: float = 0.20

# 来自已核验的静态 compact_up20 摄像头安装配置，不是可传入的回合参数。
# 外部调用者不能用 settings 或其它输入覆盖这一方向。
FIXED_COMPACT_UP20_PEG_AXIS_CV = (0.0, 0.88640917, 0.46290257)


def _fail(reason: str, detail: dict | None = None) -> dict[str, Any]:
    return {'schema':'FR3_PEG_DEPTH_ONLY_SURFACE_V01','surface_valid':False,
            'reason':reason,'coordinate_frame':'wrist_cv_optical',
            'certified_for_control':False,'detail':detail or {}}


def _unit(x):
    x=np.asarray(x,dtype=np.float64)
    norm=float(np.linalg.norm(x))
    if not np.isfinite(norm) or norm<1e-10:
        raise ValueError('DEGENERATE_VECTOR')
    return x/norm


def _cylinder(points: np.ndarray):
    """可见侧壁 3D 点的 PCA 轴+正交平面圆拟合；不推断被遮挡的端面。"""
    c=points.mean(axis=0)
    eigen, vec=np.linalg.eigh(np.cov((points-c).T))
    axis=_unit(vec[:,-1])
    e1=np.array([1.,0.,0.]);e1=e1-float(e1@axis)*axis
    if np.linalg.norm(e1)<.1:
        e1=np.array([0.,1.,0.]);e1=e1-float(e1@axis)*axis
    e1=_unit(e1);e2=_unit(np.cross(axis,e1))
    q=np.column_stack(((points-c)@e1,(points-c)@e2))
    sol,*_=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),(q*q).sum(axis=1),rcond=None)
    r2=float(sol[2]+sol[:2]@sol[:2])
    if r2<=0 or not np.isfinite(r2): raise ValueError('INVALID_CIRCLE')
    rad=float(np.sqrt(r2))
    residual=np.linalg.norm(q-sol[:2],axis=1)-rad
    p90=float(np.percentile(np.abs(residual),90))
    centerline=c+sol[0]*e1+sol[1]*e2
    projected=(points-centerline)@axis
    span=float(np.ptp(projected))
    return axis,centerline,rad,p90,span,projected



def _recover_peg_sidewall(depth, xyz, valid, core_mask, axis, centerline, radius, p90, cfg):
    """仅以深度与三维圆柱一致性、局部连贯性恢复被双侧擦除的边缘。

    不检测端面、不延伸至无深度点，也不凭标称 40mm 棒长外推出棒尖。
    返回增强掩膜和恢复点数；候选不足时保持 core 不变。
    """
    base_count = int(core_mask.sum())
    if base_count <= 0:
        return core_mask, 0
    grown = core_mask.copy()
    depth_safe = np.where(valid, depth, 0.0)
    # 在主体 PCA 圆柱坐标中定义残差，而非按图像颜色或固定图像位置筛选。
    delta = xyz - centerline
    axial = np.einsum('ijk,k->ij', delta, axis)
    radial = np.linalg.norm(delta - axial[..., None] * axis, axis=2)
    radial_tol = min(cfg.edge_recovery_radial_ceiling_m,
                     max(cfg.edge_recovery_radial_floor_m,
                         cfg.edge_recovery_p90_multiplier * p90))
    geometry_ok = valid & np.isfinite(radial) & (np.abs(radial - radius) <= radial_tol)
    # 每轮只从已有侧壁上生长 1 像素；新点必须与已接受的邻接深度连续。
    # 不允许直接以远处圆柱拟合解为起点产生新组件。
    for _ in range(cfg.edge_recovery_max_px):
        connected = np.zeros(grown.shape, dtype=bool)
        # 4 邻域足以恢复被擦除的细边，且比 8 邻域更保守。
        for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
            if dy == 1:
                src, dst = (slice(None,-1),slice(None)),(slice(1,None),slice(None))
            elif dy == -1:
                src, dst = (slice(1,None),slice(None)),(slice(None,-1),slice(None))
            elif dx == 1:
                src, dst = (slice(None),slice(None,-1)),(slice(None),slice(1,None))
            else:
                src, dst = (slice(None),slice(1,None)),(slice(None),slice(None,-1))
            close = grown[src] & valid[dst] & (
                np.abs(depth_safe[src] - depth_safe[dst]) <= cfg.smooth_neighbor_max_delta_m)
            connected[dst] |= close
        add = geometry_ok & connected & ~grown
        if not np.any(add):
            break
        grown |= add
    count = int(grown.sum() - base_count)
    # 防止异常场景发生无界吸附；超限时 fail closed，完全不输出增强点。
    if count > cfg.edge_recovery_max_added_ratio * base_count:
        return core_mask, 0
    return grown, count


def detect_peg_depth(depth_m, intrinsics_3x3_px, *, healthy=True, fresh=True,
                     settings: PegSettings=PegSettings()) -> dict[str, Any]:
    """只检测可见圆柱表面。端点是 *可见表面端点*，不是认证的真实棒尖。"""
    if not (healthy and fresh): return _fail('FRAME_HEALTH_OR_FRESHNESS_FAILED')
    try:
        z=np.asarray(depth_m,dtype=np.float64)
        K=np.asarray(intrinsics_3x3_px,dtype=np.float64)
        if z.ndim==3 and z.shape[-1]==1:z=z[...,0]
        if (z.ndim!=2 or min(z.shape)<60 or K.shape!=(3,3)
            or not np.isfinite(K).all() or K[0,0]<10 or K[1,1]<10
            or abs(K[2,2]-1)>1e-3):return _fail('DEPTH_OR_INTRINSICS_INVALID')
        valid=np.isfinite(z)&(z>settings.depth_min_m)&(z<settings.depth_max_m)
        if int(valid.sum())<2000:return _fail('INSUFFICIENT_VALID_DEPTH')
        safe=np.where(valid,z,0.)
        boundary=np.zeros(z.shape,dtype=bool)
        # depth discontinuities are a purely metric segmentation; no pixel ROI,
        # fixed per-scene depth threshold or image color used.
        for delta in (1,2,3):
            hor=(np.abs(safe[:,delta:]-safe[:,:-delta])>settings.smooth_neighbor_max_delta_m) | (~valid[:,delta:]) | (~valid[:,:-delta])
            boundary[:,delta:]|=hor; boundary[:,:-delta]|=hor
            ver=(np.abs(safe[delta:,:]-safe[:-delta,:])>settings.smooth_neighbor_max_delta_m) | (~valid[delta:,:]) | (~valid[:-delta,:])
            boundary[delta:,:]|=ver; boundary[:-delta,:]|=ver
        n, cc, stats, _ =cv2.connectedComponentsWithStats((valid&~boundary).astype('uint8'),8)
        yy,xx=np.mgrid[:z.shape[0],:z.shape[1]]
        xyz=np.stack(((xx-K[0,2])*safe/K[0,0],(yy-K[1,2])*safe/K[1,1],safe),axis=-1)
        prior=_unit(FIXED_COMPACT_UP20_PEG_AXIS_CV)
        candidates=[]
        for idx in range(1,n):
            area=int(stats[idx,cv2.CC_STAT_AREA])
            if not settings.min_surface_px<=area<=settings.max_surface_px:continue
            points=xyz[cc==idx]
            axis,centerline,rad,p90,span,projections=_cylinder(points)
            if not (settings.cylinder_radius_min_m<=rad<=settings.cylinder_radius_max_m
                    and p90<=settings.cylinder_p90_max_m
                    and span>=settings.min_visible_axis_span_m
                    and abs(float(axis@prior))>=settings.min_nominal_axis_abs_dot):continue
            # Only the nominal static camera/tool mounting axis resolves sign.
            # The true randomized mounting transform is unknown by design.
            if axis@prior<0:axis=-axis
            core_area = area
            core_mask = cc == idx
            refined_mask, recovered = _recover_peg_sidewall(
                z, xyz, valid, core_mask, axis, centerline, rad, p90, settings)
            if recovered:
                # 同一圆柱函数重新拟合；边缘与核心参数矛盾时，回退核心。
                new_points = xyz[refined_mask]
                new_axis, new_center, new_rad, new_p90, new_span, _ = _cylinder(new_points)
                if new_axis@axis < 0: new_axis = -new_axis
                consistency_ok = (
                    settings.cylinder_radius_min_m <= new_rad <= settings.cylinder_radius_max_m
                    and new_p90 <= settings.cylinder_p90_max_m
                    and abs(new_rad-rad) <= 0.0004
                    and new_axis@axis >= np.cos(np.deg2rad(1.5)))
                if consistency_ok:
                    # 不用边缘点重新定义轴和中心线：边缘混合像素会放大倾角偏差。
                    # 仅扩展已观测表面端点的采样范围，轴/半径仍由可靠 core 拟合。
                    points = new_points
                    span = float(np.ptp((points-centerline) @ axis))
                else:
                    refined_mask, recovered = core_mask, 0
            p=(points-centerline)@axis
            towards_end=centerline+float(np.percentile(p,99.7))*axis
            away_end=centerline+float(np.percentile(p,.3))*axis
            ys,xs=np.where(refined_mask)
            x,y,w,h=int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)
            candidates.append({'axis_toward_hole_nominal_signed_cv':axis.tolist(),
                'centerline_xyz_m':centerline.tolist(),
                'visible_surface_near_end_proxy_xyz_m':towards_end.tolist(),
                'visible_surface_far_end_proxy_xyz_m':away_end.tolist(),
                'fitted_radius_m':rad,'cylinder_p90_m':p90,
                'observed_axis_span_m':span,'point_support':int(len(points)),
                'core_point_support':core_area, 'recovered_edge_px':recovered,
                'bbox_xywh_px':[x,y,w,h],
                'top_cropped':bool(y==0),'bottom_cropped':bool(y+h>=z.shape[0]),
                'tip_is_certified':False})
        if len(candidates)==0:return _fail('NO_PEG_CYLINDER_WITH_VALID_GEOMETRY')
        if len(candidates)>1:return _fail('AMBIGUOUS_MULTIPLE_PEG_CYLINDERS',{'count':len(candidates)})
        return {'schema':'FR3_PEG_DEPTH_ONLY_SURFACE_V01',
                'surface_valid':True,'reason':None,
                'coordinate_frame':'wrist_cv_optical',
                'source':'depth_intrinsics_and_fixed_nominal_mount_only',
                'certified_for_control':False,
                'nominal_prior_source':'fixed_compact_up20_static_mount_not_random_mount',
                **candidates[0]}
    except (ValueError,IndexError,np.linalg.LinAlgError,FloatingPointError,cv2.error) as e:
        return _fail('PEG_GEOMETRY_EXCEPTION',{'exception_type':type(e).__name__,'message':str(e)[:240]})
