#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方案 A: 将纯深度*部分*棒孔候选放入 V2.2 既有 42/54D 字段。

绝不把候选升格为精细相对定位：relative_valid 不由本模块置 True。
本模块不接收场景真值、训练奖励、动作或 PhysX 查询接口。
仅适用于已验证的 compact_up20 静态相机安装，不支持任意新安装。
注意：该文件尚未在正式 V2.2 在线启用；必须先经过 PhysX 时延与数据流回归。
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
from typing import Mapping
import numpy as np
from depth_relative_candidate import estimate_relative_candidate

@dataclass(frozen=True)
class GeometryQuality:
    # 几何自洽性门槛，只用于是否提供*部分*特征；不代表毫米级精度认证。
    peg_radius_nominal_m: float = .010
    hole_radius_nominal_m: float = .0115
    peg_radius_tolerance_m: float = .0015
    hole_radius_tolerance_m: float = .0020
    peg_p90_max_m: float = .0008
    hole_p90_max_m: float = .0015
    min_peg_points: int = 1000
    min_ring_support: int = 250
    max_peg_cropping: str = 'top_only'  # 顶部截断允许；可见棒端仍非真实端面


def check_partial_geometry(candidate: Mapping, *, quality: GeometryQuality=GeometryQuality()):
    """仅以本帧传感器导出几何判据筛选候选；不读取独立评价真值。"""
    if not isinstance(candidate, Mapping): return False, False, 'CANDIDATE_FORMAT_INVALID'
    try:
        return _check_partial_geometry_impl(candidate,quality)
    except (TypeError,ValueError,KeyError,OverflowError,IndexError):
        return False,False,'GEOMETRY_QUALITY_FORMAT_REJECTED'


def _check_partial_geometry_impl(candidate,quality):
    peg = candidate.get('peg') or {}
    hole = candidate.get('hole') or {}
    peg_ok = bool(peg.get('surface_valid'))
    hole_ok = bool(hole.get('valid'))
    if peg_ok:
        peg_ok = (peg.get('coordinate_frame') == 'wrist_cv_optical'
            and peg.get('source') == 'depth_intrinsics_and_fixed_nominal_mount_only'
            and peg.get('nominal_prior_source') == 'fixed_compact_up20_static_mount_not_random_mount'
            and not peg.get('bottom_cropped', False)
            and not peg.get('tip_is_certified', True)
            and abs(float(peg['fitted_radius_m'])-quality.peg_radius_nominal_m) <= quality.peg_radius_tolerance_m
            and 0<=float(peg['cylinder_p90_m'])<=quality.peg_p90_max_m
            and int(peg['point_support'])>=quality.min_peg_points)
        if peg_ok:
            axis=np.asarray(peg['axis_toward_hole_nominal_signed_cv'],float)
            tip=np.asarray(peg['visible_surface_near_end_proxy_xyz_m'],float)
            peg_ok = (axis.shape==(3,) and tip.shape==(3,) and np.isfinite(axis).all()
                and np.isfinite(tip).all() and abs(np.linalg.norm(axis)-1)<.02)
    if hole_ok:
        hole_ok = (hole.get('coordinate_frame') == 'wrist_optical_cv_xright_ydown_zforward'
            and hole.get('source') == 'depth_metres_intrinsics_only'
            and abs(float(hole['fitted_radius_m'])-quality.hole_radius_nominal_m) <= quality.hole_radius_tolerance_m
            and 0<=float(hole['circle_p90_m'])<=quality.hole_p90_max_m
            and int(hole['planar_ring_support'])>=quality.min_ring_support)
        if hole_ok:
            center=np.asarray(hole['center_xyz_m'],float)
            n=np.asarray(hole['normal_camera_unit'],float)
            hole_ok = (center.shape==(3,) and n.shape==(3,) and np.isfinite(center).all()
                and np.isfinite(n).all() and abs(np.linalg.norm(n)-1)<.02)
    return bool(peg_ok),bool(hole_ok),'PARTIAL_GEOMETRY_AVAILABLE' if (peg_ok or hole_ok) else 'PARTIAL_GEOMETRY_NOT_SUPPORTED'


class PartialWristBridge:
    """在线预备接口：单调帧验证，保留原观测，按需添加 peg/hole 部分特征。

    只接收合法原观测结构、腕部深度、标定 K 和真实相机帧号。
    原相对定位 valid 如果已有则原样保留；本模块不能提升/替换它。
    """
    def __init__(self): self.reset()
    def reset(self): self.last_frame=-1

    def enrich(self, raw, *, wrist_depth_m, wrist_K, wrist_frame, sensor_healthy=True):
        if not isinstance(raw,Mapping) or raw.get('information_boundary')!='RGBD_STATIC_CALIB_ENCODERS_ONLY_NO_ORACLE':
            raise ValueError('LEGAL_OBSERVATION_PROVENANCE_INVALID')
        if set(raw)-frozenset(('format','step','qdq14','oblique','wrist','wrist_scheduled',
                'precision_geometry_fresh','descent_authorized_by_this_module',
                'not_actor_training_ready','information_boundary')):
            raise ValueError('UNEXPECTED_OBSERVATION_FIELD_STOP')
        if not isinstance(wrist_frame,(int,np.integer)) or int(wrist_frame)<0:
            raise ValueError('CAMERA_FRAME_COUNTER_INVALID')
        f=int(wrist_frame)
        if f<=self.last_frame:
            return raw, {'status':'FRAME_STALE_OR_REPEATED', 'new_partial_peg':False,'new_partial_hole':False,'precision_promoted':False}
        self.last_frame=f
        wr=raw['wrist']
        if any(('oracle' in str(k).lower() or 'physx' in str(k).lower()
                or str(k).lower().startswith(('true_','private_','mount_xy','hole_world'))) for k in wr):
            raise ValueError('PRIVATE_WRIST_FIELD_FORBIDDEN')
        if not (sensor_healthy and raw['wrist_scheduled'] and wr.get('fresh',False)):
            return raw, {'status':'FRAME_NOT_ELIGIBLE','new_partial_peg':False,'new_partial_hole':False,'precision_promoted':False}
        # 原可信相对几何永不替换；相对 mask 亦不被清零。
        if wr.get('relative_valid',False):
            return raw, {'status':'ORIGINAL_PRECISION_PRESERVED','new_partial_peg':False,'new_partial_hole':False,'precision_promoted':False}
        candidate=estimate_relative_candidate(wrist_depth_m,wrist_K,healthy=True,fresh=True)
        peg_ok,hole_ok,reason=check_partial_geometry(candidate)
        enriched=copy.deepcopy(raw)
        v=enriched['wrist']
        new_peg=bool(peg_ok and not v.get('peg_valid',False))
        new_hole=bool(hole_ok and not v.get('hole_valid',False))
        if new_peg:
            p=candidate['peg'];v['peg_valid']=True
            v['peg_tip_proxy_cw_m']=p['visible_surface_near_end_proxy_xyz_m']
            v['peg_axis_toward_hole_cw']=p['axis_toward_hole_nominal_signed_cv']
            v['peg_age_s']=0.0
        if new_hole:
            h=candidate['hole'];v['hole_valid']=True
            v['hole_center_cw_m']=h['center_xyz_m']
            v['hole_age_s']=0.0
        # 永远不改原 relative_valid/relative_age/相对几何/precision_geometry_fresh。
        # 奖励读取 wrist relative flag；此时不获精细奖励、不触发视觉成功。
        return enriched,{'status':reason, 'new_partial_peg':new_peg,
             'new_partial_hole':new_hole,'precision_promoted':False,
             'original_relative_valid':bool(wr.get('relative_valid',False)),
             'depth_only_relative_candidate_available':bool(candidate.get('relative_candidate_available')),
             'note':'PARTIAL_54D_OBSERVATION_ONLY_NOT_REWARD_OR_TERMINATION_CERTIFIED'}
