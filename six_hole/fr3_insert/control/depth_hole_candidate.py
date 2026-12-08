#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Depth-only wrist hole *candidate* detector (OFFLINE, NOT AN ONLINE PATCH).

权限白名单: 本帧 depth image (metres, optical Z), 3x3 K, frame freshness/health.
不接收 RGB、随机孔位、棒安装误差、PhysX 状态、相机真值位姿、oracle 轨迹或 seed。
输出是相机光学坐标系的孔口候选以及几何拒绝原因；没有棒尖估计。

Algorithm: estimate a dominant plane-normal cluster from local point-cloud geometry;
cluster parallel depth planes; search connected planar regions with enclosed gaps;
fit physical-radius circles to gap boundaries on the estimated plane; confirm the
inside has recessed depth rather than merely RGB darkness. Ambiguous -> reject.

This is a candidate algorithm. No claimed mm-level precision or generalized success.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    hole_diameter_m: float = 0.023  # 公知任务标称孔径，非随机真值
    min_depth_m: float = 0.05
    max_depth_m: float = 1.50
    plane_band_m: float = 0.0007
    plane_bin_m: float = 0.0005
    min_plane_support: int = 900
    min_hole_interior_px: int = 100
    min_hole_contour_area_px: int = 120
    hole_radius_min_m: float = 0.0085
    hole_radius_max_m: float = 0.0145
    circle_p90_max_m: float = 0.0025
    min_recess_m: float = 0.001
    max_recess_m: float = 0.045


def _rejected(reason: str, detail: dict | None = None) -> dict[str, Any]:
    return {
        "schema": "FR3_DEPTH_ONLY_HOLE_CANDIDATE_V01",
        "valid": False,
        "reason": reason,
        "coordinate_frame": "wrist_optical_cv_xright_ydown_zforward",
        "source": "depth_metres_intrinsics_only",
        "detail": detail or {},
    }


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm < 1e-8 or not np.isfinite(norm):
        raise ValueError("DEGENERATE_NORMAL")
    return v / norm


def _fit_circle_2d(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Algebraic 2D circle fit, full ring coverage required separately."""
    q = np.asarray(points, dtype=np.float64)
    c = q.mean(axis=0)
    x = q-c
    M = np.column_stack((2*x, np.ones(len(q))))
    solution, *_ = np.linalg.lstsq(M, (x*x).sum(axis=1), rcond=None)
    center = c + solution[:2]
    radius = float(np.median(np.linalg.norm(q-center, axis=1)))
    residual_p90 = float(np.percentile(abs(np.linalg.norm(q-center, axis=1)-radius),90))
    return center, radius, residual_p90


def detect_hole(depth_m, intrinsics_3x3_px, *, healthy=True,
                fresh=True, settings: Settings = Settings()) -> dict[str, Any]:
    """Read-only depth-only candidate. Fails closed for invalid/stale sensor frames.

    Important: this function has NO RGB argument, NO q/FK argument, and NO
    episode-randomization parameter. The calling layer must validate provenance.
    """
    if not healthy or not fresh:
        return _rejected("FRAME_HEALTH_OR_FRESHNESS_FAILED")
    try:
        z = np.asarray(depth_m, dtype=np.float64)
        K = np.asarray(intrinsics_3x3_px, dtype=np.float64)
        if z.ndim==3 and z.shape[-1]==1:
            z=z[...,0]
        if z.ndim != 2 or min(z.shape)<60 or K.shape != (3,3) or not np.isfinite(K).all() or K[0,0]<10 or K[1,1]<10:
            return _rejected("DEPTH_OR_INTRINSICS_INVALID")
        if abs(float(K[2,2])-1)>1e-3:
            return _rejected("INTRINSICS_CONVENTION_INVALID")
        h,w = z.shape
        valid = np.isfinite(z)&(z>settings.min_depth_m)&(z<settings.max_depth_m)
        if int(valid.sum())<3000:
            return _rejected("INSUFFICIENT_VALID_DEPTH")
        yy,xx = np.mgrid[:h,:w]
        clean = np.where(valid,z,np.nan)
        xyz = np.stack(((xx-K[0,2])*clean/K[0,0],
                        (yy-K[1,2])*clean/K[1,1],clean),axis=-1)

        # Local 3D tangent vectors: edge normals are rejected by consistency gate.
        vx = np.roll(xyz,-2,axis=1)-np.roll(xyz,2,axis=1)
        vy = np.roll(xyz,-2,axis=0)-np.roll(xyz,2,axis=0)
        normals=np.cross(vx,vy)
        norm=np.linalg.norm(normals,axis=2,keepdims=True)
        normals=np.divide(normals,norm,out=np.zeros_like(normals),
                          where=np.isfinite(norm)&(norm>1e-8))
        normals[~np.isfinite(normals)]=0
        normals[normals[:,:,2]<0]*=-1  # sign orientation is camera facing, not a hole oracle
        normal_valid=(np.linalg.norm(normals,axis=2)>.95)&valid
        normal_valid[:3]=False; normal_valid[-3:]=False
        normal_valid[:,:3]=False; normal_valid[:,-3:]=False
        if int(normal_valid.sum())<1000:
            return _rejected("INSUFFICIENT_LOCAL_PLANAR_EVIDENCE")

        # Vote for the dominant local planar orientation with a coarse normal histogram.
        quant = np.round(normals[normal_valid][::5],1)
        uniq, counts = np.unique(quant,axis=0,return_counts=True)
        idx = np.argsort(counts)[::-1]
        if counts[idx[0]]<60:
            return _rejected("NO_DOMINANT_PLANE_NORMAL")
        center_n = _unit(uniq[idx[0]])
        near_normal = normal_valid & ((normals@center_n)>.98)
        n = _unit(np.median(normals[near_normal],axis=0))
        aligned = normal_valid & ((normals@n)>.985)
        offset = np.einsum('ijk,k->ij',np.where(np.isfinite(xyz),xyz,0),n)

        # Find separated peaks in signed plane offset; top surface and table may
        # be parallel, but only a plane with an enclosed 3D hole is accepted.
        samples=offset[aligned]
        lo=float(samples.min())-.001
        hi=float(samples.max())+.001
        bins=np.arange(lo,hi+settings.plane_bin_m,settings.plane_bin_m)
        if len(bins)>4000:
            return _rejected("DEPTH_RANGE_UNSUPPORTED")
        hist,edges=np.histogram(samples,bins)
        order=np.argsort(hist)[::-1]
        offset_hypotheses=[]
        for k in order:
            if len(offset_hypotheses)>=7:break
            if hist[k]<120:break
            d=float((edges[k]+edges[k+1])/2)
            if all(abs(d-u)>0.003 for u in offset_hypotheses):
                offset_hypotheses.append(d)
        if not offset_hypotheses:
            return _rejected("NO_PLANE_OFFSET_PEAK")

        candidates=[]
        for d0 in offset_hypotheses:
            near = aligned & (abs(offset-d0)<0.0012)
            if int(near.sum())<settings.min_plane_support:continue
            # Re-estimate plane from depth, without object identity/colored masks.
            plane_pts=xyz[near]
            plane_ctr=np.median(plane_pts,axis=0)
            eig,vec=np.linalg.eigh(np.cov((plane_pts-plane_ctr).T))
            pn=_unit(vec[:,0]);pn=pn if pn@n>0 else -pn
            if pn@n < 0.97:continue
            pd=float(np.median(xyz[near]@pn))
            residual=np.abs(np.einsum('ijk,k->ij',np.where(np.isfinite(xyz),xyz,0),pn)-pd)
            plane_mask = aligned & (residual<settings.plane_band_m)
            plane_mask=cv2.morphologyEx(plane_mask.astype('uint8'),cv2.MORPH_CLOSE,
                                      np.ones((3,3),np.uint8))
            ncc,cc,stats,_=cv2.connectedComponentsWithStats(plane_mask,8)
            for component in range(1,ncc):
                if stats[component,cv2.CC_STAT_AREA]<settings.min_plane_support:continue
                comp=(cc==component).astype('uint8')*255
                contours,hierarchy=cv2.findContours(comp,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
                if hierarchy is None:continue
                for j,outline in enumerate(contours):
                    if hierarchy[0,j,3]<0 or len(outline)<10:continue
                    area=float(cv2.contourArea(outline))
                    if area<settings.min_hole_contour_area_px or area>h*w*.20:continue
                    bx,by,bw,bh=cv2.boundingRect(outline)
                    if min(bw,bh)<12 or bx<4 or by<4 or bx+bw>=w-4 or by+bh>=h-4:
                        continue  # truncated hole is not a reliable full circle
                    # Projection of contour pixel rays onto fitted plane.
                    uv=outline[:,0,:].astype('float64')[::max(1,len(outline)//160)]
                    ray=np.column_stack(((uv[:,0]-K[0,2])/K[0,0],
                                         (uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))))
                    denom=ray@pn
                    if np.min(abs(denom))<.08:continue
                    scale=pd/denom
                    if np.any(scale<settings.min_depth_m) or np.any(scale>settings.max_depth_m):continue
                    ring=ray*scale[:,None]
                    ref=ring.mean(axis=0)
                    axis_x = np.array([1.,0.,0.]);axis_x -= axis_x@pn*pn
                    if np.linalg.norm(axis_x)<.1:
                        axis_x=np.array([0.,1.,0.]);axis_x -= axis_x@pn*pn
                    axis_x=_unit(axis_x);axis_y=_unit(np.cross(pn,axis_x))
                    r2d=np.column_stack(((ring-ref)@axis_x,(ring-ref)@axis_y))
                    center_uvplane, radius, ring_p90=_fit_circle_2d(r2d)
                    if not settings.hole_radius_min_m<=radius<=settings.hole_radius_max_m:continue
                    if ring_p90>settings.circle_p90_max_m:continue
                    center=ref+center_uvplane[0]*axis_x+center_uvplane[1]*axis_y
                    # Require recess with valid depth INSIDE the loop, reject planar false holes.
                    polygon=np.zeros((h,w),np.uint8)
                    cv2.drawContours(polygon,[outline],-1,1,thickness=-1)
                    interior=polygon.astype(bool)&valid
                    if int(interior.sum())<settings.min_hole_interior_px:continue
                    signed=(np.einsum('ijk,k->ij',np.where(np.isfinite(xyz),xyz,0),pn)-pd)
                    recess=signed[interior]
                    median_recess=float(np.median(recess))
                    fraction=float(np.mean(recess>settings.min_recess_m))
                    if not settings.min_recess_m<median_recess<settings.max_recess_m or fraction<.60:continue
                    # Local surrounding plane must be present on multiple sides.
                    dilated=cv2.dilate(polygon,np.ones((9,9),np.uint8)).astype(bool)
                    ring_count=int(np.sum(dilated&~polygon.astype(bool)&plane_mask.astype(bool)))
                    if ring_count<100:continue
                    candidates.append(dict(center_xyz_m=center.tolist(),normal_camera_unit=pn.tolist(),
                                           fitted_radius_m=radius,circle_p90_m=ring_p90,
                                           depth_recess_m=median_recess,inside_depth_support=int(interior.sum()),
                                           planar_ring_support=ring_count,opening_center_uv_px=[float((K[0,0]*center[0]/center[2]+K[0,2])),float((K[1,1]*center[1]/center[2]+K[1,2]))],
                                           plane_support=int(stats[component,cv2.CC_STAT_AREA])))
        # One real candidate can be duplicated by nearby plane hypotheses.
        distinct=[]
        for c in sorted(candidates,key=lambda z:-z['planar_ring_support']):
            if all(np.linalg.norm(np.asarray(c['center_xyz_m'])-np.asarray(v['center_xyz_m']))>0.007 for v in distinct):
                distinct.append(c)
        if not distinct:
            return _rejected("NO_VERIFIED_DEPTH_RECESS_AND_CIRCLE",
                             {"dominant_plane_normal":n.tolist(),"plane_hypotheses":len(offset_hypotheses)})
        if len(distinct)>1:
            return _rejected("AMBIGUOUS_MULTIPLE_DEPTH_HOLES",{"num_candidates":len(distinct)})
        return {"schema":"FR3_DEPTH_ONLY_HOLE_CANDIDATE_V01",
                "valid":True,"reason":None,
                "coordinate_frame":"wrist_optical_cv_xright_ydown_zforward",
                "source":"depth_metres_intrinsics_only",**distinct[0],
                "certified_for_control":False}
    except (ValueError, IndexError, np.linalg.LinAlgError, FloatingPointError, cv2.error) as exc:
        return _rejected("GEOMETRY_EXCEPTION",{"exception_type":type(exc).__name__,"message":str(exc)[:240]})
