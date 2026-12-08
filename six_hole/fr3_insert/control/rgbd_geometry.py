"""Diagnostic candidate only. RGB-D and fixed nominal geometry, no simulation state."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from depth_peg_candidate import detect_peg_depth, FIXED_COMPACT_UP20_PEG_AXIS_CV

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
