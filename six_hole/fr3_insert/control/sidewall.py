"""Offline candidate only. No RGB, scene truth, USD queries, seed, or policy inputs.
Assumes fixed vertical, concentric cylindrical socket; verify nominal dimensions
and camera conventions before any deployment. Depth is optical Z in metres.
"""
import numpy as np

def estimate(depth_m, K, *, eye=(.82,-.3,.73), target=(.5,0,.4),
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
