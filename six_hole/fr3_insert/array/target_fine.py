"""Depth-only target rim refinement. Development diagnostic; no action outputs."""
import numpy as np, cv2
from scipy.optimize import least_squares
from wrist_fusion import wrist_extrinsics
from depth_peg_candidate import detect_peg_depth


def measure(depth,K,model,q7,anchor,*,fresh=True,healthy=True):
    fail=lambda reason,**kw:dict(valid=False,reason=reason,**kw)
    if not fresh or not healthy:return fail('STALE_OR_UNHEALTHY')
    a=np.asarray(anchor,float);z=np.asarray(depth,float).squeeze();K=np.asarray(K,float)
    if a.shape!=(3,) or not np.isfinite(a).all() or abs(a[2]-.4)>1e-6:return fail('ANCHOR_INVALID')
    if z.ndim!=2 or K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:return fail('BAD_DEPTH_K')
    eye,R=wrist_extrinsics(model,q7);v,u=np.indices(z.shape);r=np.stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)),axis=-1);rB=r@R.T
    good=np.isfinite(z)&(z>.05)&(z<1.5)&(rB[...,2]<-1e-5)
    p=eye+np.where(good,z,0)[...,None]*rB
    # Known fixture mouth height is static, not measured episode truth. No RGB.
    t=np.zeros_like(z);np.divide(.4-eye[2],rB[...,2],out=t,where=good)
    xy=(eye+t[...,None]*rB)[...,:2];rad=np.linalg.norm(xy-a[:2],axis=-1)
    top=good&(abs(p[...,2]-.4)<.0008);below=good&(p[...,2]<.398)&(p[...,2]>.365)
    # Use only depth discontinuities from solid plane to genuine recess, not occlusion edges.
    edge=top&cv2.dilate(below.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)&(abs(rad-.0115)<.004)
    edge[:2]=edge[-2:]=False;edge[:,:2]=edge[:,-2:]=False
    pts=xy[edge];inside=int((below&(rad<.009)).sum())
    if len(pts)<30 or inside<20:return fail('RIM_OR_RECESS_INSUFFICIENT',rim_points=len(pts),recess_points=inside)
    # Optimize within 4 mm of locked target. Adjacent centers 30 mm apart.
    fit=least_squares(lambda d:np.linalg.norm(pts-(a[:2]+d),axis=1)-.0115,np.zeros(2),bounds=(-.004,.004),loss='soft_l1',f_scale=.0004)
    c=a[:2]+fit.x;res=np.abs(fit.fun);ok=res<.0008
    if ok.sum()<30:return fail('RIM_CONSENSUS_LOW',rim_points=len(pts),inliers=int(ok.sum()))
    angles=np.sort(np.arctan2(*(pts[ok]-c).T[::-1]));cov=float(np.degrees(2*np.pi-np.diff(np.r_[angles,angles[0]+2*np.pi]).max()))
    if cov<90 or np.linalg.norm(fit.x)>.0035 or ok.mean()<.55:return fail('RIM_FIT_UNCERTAIN',coverage_deg=cov,shift_mm=float(np.linalg.norm(fit.x)*1000),inlier_fraction=float(ok.mean()))
    center=np.r_[c,.4];peg=detect_peg_depth(z,K,healthy=healthy,fresh=fresh)
    out=dict(valid=True,reason='TARGET_RIM_CANDIDATE',hole_center_B_m=center.tolist(),coverage_deg=cov,rim_points=len(pts),inliers=int(ok.sum()),p90_mm=float(np.percentile(res[ok],90)*1000),peg=peg,relative_valid=False,certified_for_control=False)
    if not peg.get('surface_valid'):return out
    # Same relative entry-error / rotation / gap-proxy meanings as old RGB-D geometry.
    n=R.T@np.array([0.,0.,-1.]);hc=R.T@(center-eye);p0=np.asarray(peg['centerline_xyz_m']);axis=np.asarray(peg['axis_toward_hole_nominal_signed_cv']);tip=np.asarray(peg['visible_surface_near_end_proxy_xyz_m']);den=axis@n
    if den<.5:return out
    inter=p0+((hc-p0)@n)/den*axis
    out.update(relative_valid=True,entry_error_cv_m=(hc-inter).tolist(),rotation_error_cv=np.cross(axis,n).tolist(),gap_proxy_m=float((hc-tip)@n),tip_certified=False)
    return out
