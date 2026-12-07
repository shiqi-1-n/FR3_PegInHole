"""PRIVATE, isolated physical-reset scorer. Never import from policy/action/vision.

Raycasts explicitly query PhysX COLLISION shapes, not USD transforms. Failure to
obtain a supported query or physical evidence blocks training. Scene queries
must not be fed into Actor, IK, perception or the PPO rollout observations.
"""
from __future__ import annotations
import math
import numpy as np
from nominal_fr3_kinematics import quat_rot


def ray_plan_peg(link8_xyz_w, link8_quat_wxyz, mount_xy, mount_rpy_deg, nominal_R_link8_peg):
    pos=np.asarray(link8_xyz_w,float)
    R=quat_rot(link8_quat_wxyz)
    nom=np.asarray(nominal_R_link8_peg,float)
    if pos.shape!=(3,) or nom.shape!=(3,3) or not np.isfinite(pos).all() or not np.isfinite(nom).all():
        raise ValueError('PHYSX_PEG_RAY_INPUT_INVALID')
    rx,ry=np.deg2rad(mount_rpy_deg)
    cx,sx=np.cos(rx),np.sin(rx);cy,sy=np.cos(ry),np.sin(ry)
    Rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rpeg=R@nom@Rx@Ry
    center=pos+R@(np.r_[np.asarray(mount_xy,float),0.])+Rpeg@np.array([0.,0.,-.020])
    ax=Rpeg@np.array([0.,0.,1.])
    tangents=[]
    for basis in (np.array([1.,0.,0.]),np.array([0.,1.,0.])):
        t=basis-basis.dot(ax)*ax
        if np.linalg.norm(t)<0.3:continue
        t=t/np.linalg.norm(t)
        for sign in (-1,1):tangents.append(sign*t)
    # Two longitudinal sections measure BOTH center offset and actual axis tilt.
    # 25mm off the cylinder axis: expected first surface = 15mm, radius 10mm.
    return [(center+ax*longitudinal+.025*t,-t,.015)
            for longitudinal in (-.012,.012) for t in tangents]


def hole_ray_plan(center):
    p=np.asarray(center,float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('HOLE_CENTER_INVALID')
    # Top ring at known 23mm bore, 140mm plate; 17mm radius intersects annulus.
    # Hole-center ray should continue to bottom plate at 30mm below entrance.
    return [('wall',p+np.array([.017,0,.02]),np.array([0.,0.,-1.]),.02),
            ('bottom',p+np.array([0.,0.,.02]),np.array([0.,0.,-1.]),.05)]


def _hit_expected(result, required_path, expected_dist, tolerance=.0015):
    if not isinstance(result,dict) or not result.get('hit',False):return False
    collider=str(result.get('collision',''))
    try: distance=float(result.get('distance',float('nan')))
    except (ValueError,TypeError):return False
    return required_path in collider and math.isfinite(distance) and abs(distance-expected_dist)<=tolerance


def query_colliders(query, peg_rays, hole_rays):
    """Caller gives PhysicsSceneQuery.raycast_closest through a PRIVATE scorer.

    Output contains raw path/distance for independent forensic inspection.
    No pass can be returned if the installed build has no usable query API.
    """
    import carb
    rows=[];peg_hits=0;wall_hits=0
    peg_surface=[]
    for kind, plans in (('peg',[(o,d,dist,'PegCollider') for o,d,dist in peg_rays]),
                        ('hole',[(o,d,dist,'/'+name) for name,o,d,dist in hole_rays])):
        for origin,direction,expected,path in plans:
            origin=tuple(float(x) for x in origin)
            direction=tuple(float(x) for x in direction)
            raw=query.raycast_closest(carb.Float3(*origin),carb.Float3(*direction),.075)
            tol=.0015 if kind=='peg' else .003
            ok=_hit_expected(raw,path,expected,tol)
            rows.append({'kind':kind,'expected_collider_suffix':path,'expected_distance_m':expected,
                         'origin_w_m':origin,'direction_w':direction,
                         'actual_collider':str(raw.get('collision','')) if isinstance(raw,dict) else 'MISSING',
                         'actual_distance_m':float(raw.get('distance',float('nan'))) if isinstance(raw,dict) else None,
                         'match':bool(ok)})
            if kind=='peg':
                peg_hits+=int(ok)
                peg_surface.append(np.asarray(origin)+float(raw.get('distance',float('nan')))*np.asarray(direction) if ok else None)
            else:wall_hits+=int(ok)
    peg_centers=None;peg_axis=None
    if peg_hits==len(peg_rays) and len(peg_rays)==8:
        # Each four-ray section has opposite x/y surface hits. Opposite
        # surface midpoints cancel the 10mm cylinder radius geometrically.
        centers=[]
        for start in (0,4):
            hits=peg_surface[start:start+4]
            centers.append((hits[0]+hits[1]+hits[2]+hits[3])*.25)
        peg_centers=np.stack(centers)
        d=peg_centers[1]-peg_centers[0]
        if np.linalg.norm(d)>1e-8:peg_axis=d/np.linalg.norm(d)
    return {'measured_peg_centers_w_m':peg_centers.tolist() if peg_centers is not None else None,
            'measured_peg_axis_w':peg_axis.tolist() if peg_axis is not None else None,
            'peg_ray_count':len(peg_rays),'peg_hits':peg_hits,
            'hole_ray_hits':wall_hits,'rows':rows,
            'physx_collider_synced':bool(peg_hits==8 and wall_hits==2 and peg_axis is not None)}
