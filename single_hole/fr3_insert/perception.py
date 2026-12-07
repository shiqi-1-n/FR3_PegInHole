"""FR3 perception: final E inference implementation."""
from __future__ import annotations

# Hole Center Estimator
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

# Legal Global Fusion
import math


# Sidewall

def estimate_sidewall(depth_m, K, *, eye=(.82,-.3,.73), target=(.5,0,.4),
             plane_z=.4, fresh=True, healthy=True):
    def bad(reason): return {'valid':False,'reason':reason}
    if not fresh or not healthy: return bad('FRAME_UNAVAILABLE')
    z=np.asarray(depth_m,float); K=np.asarray(K,float)
    E=np.asarray(eye,float); F=np.asarray(target,float)-E
    if z.ndim!=2 or K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.isfinite(F).all() or not np.isfinite(E).all() or np.linalg.norm(F)<1e-8: return bad('INPUT_INVALID')
    F/=np.linalg.norm(F); R=np.cross(F,[0,0,1]); nr=np.linalg.norm(R)
    if nr<1e-8: return bad('CAMERA_DEGENERATE')
    R/=nr; D=-np.cross(R,F); rot=np.stack([R,D,F],1)
    y,x=np.indices(z.shape); z=np.where(np.isfinite(z)&(z>0),z,np.nan)
    cam=np.stack([(x-K[0,2])/K[0,0]*z,(y-K[1,2])/K[1,1]*z,z],-1); p=cam@rot.T+E
    # Fixed workcell ROI and known 30 mm wall height; never centred on actual hole.
    sel=(p[:,:,2]>plane_z-.026)&(p[:,:,2]<plane_z-.005)&(p[:,:,0]>.39)&(p[:,:,0]<.61)&(abs(p[:,:,1])<.11)
    q=p[sel]; xy=q[:,:2]
    if len(q)<100: return bad('INSUFFICIENT_DEPTH_POINTS')
    # Deterministic RANSAC. 32–38 mm radius is a development candidate range,
    # inferred from observed geometry, not yet verified against nominal CAD.
    ids=np.random.default_rng(0).integers(0,len(q),size=(512,3)); pts=xy[ids]
    u=pts[:,1:]-pts[:,:1]; a=2*u[:,0]; b=2*u[:,1]; c=(u[:,0]**2).sum(1); d=(u[:,1]**2).sum(1)
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]; ok=abs(det)>1e-6
    a,b,c,d,det,pts=[v[ok] for v in (a,b,c,d,det,pts)]
    cen=np.stack([(c*b[:,1]-a[:,1]*d)/det,(a[:,0]*d-c*b[:,0])/det],1)+pts[:,0]
    rad=np.linalg.norm(cen-pts[:,0],axis=1); ok=(rad>.032)&(rad<.038); cen,rad=cen[ok],rad[ok]
    if not len(cen): return bad('NO_CYLINDER_HYPOTHESIS')
    residual=abs(np.linalg.norm(xy[None,:,:]-cen[:,None,:],axis=2)-rad[:,None]); support=(residual<.0004).sum(1); ix=np.argmax(support)
    select=residual[ix]<.0004
    if select.sum()<100 or select.mean()<.6: return bad('INSUFFICIENT_CONSENSUS')
    # Reject competing, well-supported, distinct centres.
    if np.any((support>=.90*support[ix])&(np.linalg.norm(cen-cen[ix],axis=1)>.002)): return bad('AMBIGUOUS_CENTRE')
    v=xy[select]; m=v.mean(0); vv=v-m
    sol,*_=np.linalg.lstsq(np.c_[2*vv,np.ones(len(v))],(vv*vv).sum(1),rcond=None); ct=m+sol[:2]
    dist=np.linalg.norm(v-ct,axis=1); rr=np.median(dist); p90=np.percentile(abs(dist-rr),90)
    angles=np.sort(np.arctan2(*(v-ct).T[::-1])); cov=360-np.degrees(np.diff(np.r_[angles,angles[0]+2*np.pi]).max()); span=np.ptp(q[select,2])
    if not (.032<rr<.038 and p90<.0004 and cov>=100 and span>=.010): return bad('CYLINDER_GEOMETRY_REJECTED')
    return {'valid':True,'center_world_m':[float(ct[0]),float(ct[1]),float(plane_z)],'radius_mm':float(rr*1000),'p90_residual_mm':float(p90*1000),'coverage_deg':float(cov),'height_span_mm':float(span*1000),'support':int(select.sum()),'total_roi_points':int(len(q)),'diagnostic_only':True}

# Depth Hole Candidate
#!/usr/bin/env python3
# -*- coding: utf-8 -*-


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

# Depth Peg Candidate
#!/usr/bin/env python3
# -*- coding: utf-8 -*-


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


def _peg_unit(x):
    x=np.asarray(x,dtype=np.float64)
    norm=float(np.linalg.norm(x))
    if not np.isfinite(norm) or norm<1e-10:
        raise ValueError('DEGENERATE_VECTOR')
    return x/norm


def _cylinder(points: np.ndarray):
    """可见侧壁 3D 点的 PCA 轴+正交平面圆拟合；不推断被遮挡的端面。"""
    c=points.mean(axis=0)
    eigen, vec=np.linalg.eigh(np.cov((points-c).T))
    axis=_peg_unit(vec[:,-1])
    e1=np.array([1.,0.,0.]);e1=e1-float(e1@axis)*axis
    if np.linalg.norm(e1)<.1:
        e1=np.array([0.,1.,0.]);e1=e1-float(e1@axis)*axis
    e1=_peg_unit(e1);e2=_peg_unit(np.cross(axis,e1))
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
        prior=_peg_unit(FIXED_COMPACT_UP20_PEG_AXIS_CV)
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

# Depth Relative Candidate
#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def estimate_relative_candidate(depth_m, intrinsics_3x3_px, *, healthy=True,fresh=True):
    peg=detect_peg_depth(depth_m,intrinsics_3x3_px,healthy=healthy,fresh=fresh)
    hole=detect_hole(depth_m,intrinsics_3x3_px,healthy=healthy,fresh=fresh)
    out={'schema':'FR3_DEPTH_ONLY_RELATIVE_DIAGNOSTIC_V01',
         'peg':peg,'hole':hole,'relative_candidate_available':False,
         'relative_valid_for_control':False,
         'status':'CANDIDATE_NOT_CERTIFIED_FOR_CONTROL',
         'reason':'PEG_OR_HOLE_INVALID'}
    if not peg.get('surface_valid') or not hole.get('valid'):
        return out
    tip=np.asarray(peg['visible_surface_near_end_proxy_xyz_m'])
    center=np.asarray(hole['center_xyz_m'])
    hole_n=np.asarray(hole['normal_camera_unit']);hole_n/=np.linalg.norm(hole_n)
    disp=center-tip
    gap=float(disp@hole_n)
    rad=float(np.linalg.norm(disp-gap*hole_n))
    axis=np.asarray(peg['axis_toward_hole_nominal_signed_cv'])
    tilt=float(np.arccos(np.clip(axis@hole_n,-1,1)))
    out.update({'relative_candidate_available':True, 'reason':None,
        'candidate_hole_minus_visible_surface_end_xyz_m':disp.tolist(),
        'candidate_radial_offset_m':rad,'candidate_axial_gap_m':gap,
        'candidate_axis_tilt_rad':tilt,
        'caveat':'hole_center_and_peg_visible_end_may_be_biased; neither tip nor relative pose is certified'})
    return out

# Partial Wrist Bridge
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
from typing import Mapping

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

# Rgbd Geometry
from scipy.optimize import least_squares

def unit(v):
    return v/np.linalg.norm(v)

def hole(rgb, depth, K):
    z=np.asarray(depth,dtype=float).squeeze(); K=np.asarray(K,dtype=float)
    rgb=np.asarray(rgb,dtype=float); r,g,b=rgb.transpose(2,0,1)
    valid=np.isfinite(z)&(z>.05)&(z<1.5)
    blue=(b-r>20)&(g-r>20)&valid
    y,x=np.indices(z.shape); rays=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(z)],-1)
    xyz=rays*np.where(valid,z,np.nan)[...,None]
    normals=np.cross(np.roll(xyz,-2,1)-np.roll(xyz,2,1),np.roll(xyz,-2,0)-np.roll(xyz,2,0)); norms=np.linalg.norm(normals,axis=-1)
    normals=normals/np.maximum(norms[...,None],1e-12)
    prior=np.array(FIXED_COMPACT_UP20_PEG_AXIS_CV)
    planar=blue&(np.abs(normals@prior)>.97); planar[:3]=planar[-3:]=False;planar[:,:3]=planar[:,-3:]=False
    if planar.sum()<100: raise ValueError('NO_TOP_PLANE')
    offsets=xyz[planar]@prior; hist,edges=np.histogram(offsets,bins=np.arange(offsets.min()-.001,offsets.max()+.002,.0005)); off=(edges[hist.argmax()]+edges[hist.argmax()+1])/2
    pts=xyz[planar & (np.abs(xyz@prior-off)<.003)]
    if len(pts)<100:raise ValueError('NO_PLANE_SUPPORT')
    _,v=np.linalg.eigh(np.cov(pts.T)); n=v[:,0]; n=n if n@prior>0 else -n
    d=np.median(pts@n); signed=xyz@n-d
    top=blue&(abs(signed)<.0005); recess=blue&(signed>.0015)
    # top pixels bordering recessed blue pixels, excluding external silhouette and peg
    near=cv2.dilate(recess.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
    edge=top&near; uv=np.argwhere(edge); ray=rays[edge]; ring=ray*(d/(ray@n))[:,None]
    if len(ring)<30:raise ValueError('NO_ARC')
    e1=unit(np.array([1.,0.,0.])-n*n[0]);e2=unit(np.cross(n,e1)); ref=ring.mean(0); q=(ring-ref)@np.stack([e1,e2],1)
    sol=np.linalg.lstsq(np.column_stack([2*q,np.ones(len(q))]),(q*q).sum(1),rcond=None)[0][:2]
    # Deterministic two-point fixed-radius hypotheses, robust to outer wall contamination.
    rng=np.random.default_rng(0); pairs=rng.integers(0,len(q),(1000,2)); a,b=q[pairs[:,0]],q[pairs[:,1]]; delta=b-a; length=np.linalg.norm(delta,axis=1); ok=(length>.004)&(length<.023); a,b,delta,length=a[ok],b[ok],delta[ok],length[ok]; mid=(a+b)/2; perp=np.stack([-delta[:,1],delta[:,0]],1)/length[:,None]; h=np.sqrt(.0115**2-(length/2)**2); hypotheses=np.concatenate([mid+perp*h[:,None],mid-perp*h[:,None],sol[None,:]]); residual=np.abs(np.linalg.norm(hypotheses[:,None,:]-q[None,:,:],axis=2)-.0115); score=(residual<.0006).sum(1); sol=hypotheses[score.argmax()]
    # fixed radius robust fit; candidate only, no absolute accuracy claim
    fit=least_squares(lambda c:np.linalg.norm(q-c,axis=1)-.0115,sol,loss='soft_l1',f_scale=.0004)
    err=np.abs(fit.fun); inlier=err<.0008
    if inlier.sum()<30:raise ValueError('NO_RADIUS_CONSENSUS')
    fit=least_squares(lambda c:np.linalg.norm(q[inlier]-c,axis=1)-.0115,fit.x,loss='soft_l1',f_scale=.0003)
    angles=np.sort(np.arctan2(*(q[inlier]-fit.x).T[::-1])); coverage=2*np.pi-np.diff(np.r_[angles,angles[0]+2*np.pi]).max()
    if coverage<np.pi/2:raise ValueError('ARC_COVERAGE_LOW')
    center=ref+fit.x[0]*e1+fit.x[1]*e2
    return dict(center=center.tolist(),axis=n.tolist(),support=int(inlier.sum()),raw_support=len(ring),coverage_deg=float(np.degrees(coverage)),p90_mm=float(np.percentile(abs(fit.fun),90)*1000),plane_support=len(pts))

def observe(rgb,depth,K,*,healthy=True,fresh=True):
    out={'valid':False,'certified_for_control':False,'frame':'wrist_cv_optical'}
    if not healthy or not fresh:return dict(out,reason='STALE_OR_UNHEALTHY')
    try:
        peg=detect_peg_depth(depth,K); out['peg']=peg
        h=hole(rgb,depth,K);out['hole']=h
        if not peg['surface_valid']:return dict(out,reason=peg['reason'])
        p=np.array(peg['centerline_xyz_m']);u=np.array(peg['axis_toward_hole_nominal_signed_cv']);c=np.array(h['center']);n=np.array(h['axis'])
        if abs(n@u)<.5:return dict(out,reason='AXIS_INTERSECTION_DEGENERATE')
        inter=p+((c-p)@n)/(u@n)*u
        tip=np.array(peg['visible_surface_near_end_proxy_xyz_m'])
        return dict(out,valid=True,reason=None,entry_error_cv_m=(c-inter).tolist(),rotation_error_cv=np.cross(u,n).tolist(),gap_proxy_m=float((c-tip)@n),tip_certified=False)
    except (ValueError,IndexError,TypeError,np.linalg.LinAlgError,cv2.error) as e:return dict(out,reason=str(e))
