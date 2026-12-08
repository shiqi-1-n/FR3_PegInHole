"""FR3 Phase1-A: explicit, NON-PRIVILEGED nominal gravity feedforward.

Only reads once from static FR3 USD link MassAPI and frozen nominal joint-chain.
At control time accepts ONLY measured q7. No PhysX gravity-force getter,
no scene/peg/hole pose, no randomized mount parameters, no online oracle.

All units SI: kg, m, rad, N.m. Incomplete model => raise, not guess.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np
from nominal_fr3_kinematics import rigid, local_frame, axis_angle_matrix

LINKS=tuple(f'fr3_link{i}' for i in range(1,9))
G0=9.81


def _finite_vec(v,n,label):
    arr=np.asarray(v,dtype=float)
    if arr.shape!=(n,) or not np.isfinite(arr).all():
        raise ValueError(label+'_INVALID')
    return arr

@dataclass(frozen=True)
class StaticMass:
    link: str
    mass_kg: float
    com_link_m: tuple


class NominalGravityModel:
    """Pure static model: g(q)= d(sum(m*g*z_com(q)))/dq.

    Sign: compensation is +dU/dq, opposite generalized gravity force.
    Numerical central differences make implementation independently auditable
    without introducing an unverified robot-specific torque convention.
    """
    def __init__(self,kin,masses,gravity=G0):
        self.kin=kin
        masses=list(masses)
        if tuple(m.link for m in masses)!=LINKS:
            raise ValueError('NOMINAL_G_LINK_ORDER_OR_COVERAGE_INVALID')
        if not math.isfinite(gravity) or not (9.0<gravity<10.5):
            raise ValueError('NOMINAL_G_ACCELERATION_INVALID')
        self.g=float(gravity)
        for m in masses:
            mass=float(m.mass_kg)
            com=_finite_vec(m.com_link_m,3,'NOMINAL_G_COM_'+m.link)
            # FR3 link8 may be an inertial-less, FIXED tool frame (as in
            # published FR3 descriptions). It is never an extra eighth arm
            # motor; this zero is a *nominal design convention*, NOT a claim
            # that a PhysX rigid-body fallback or attached gripper weighs 0 kg.
            # The reader must prove absent/explicitly-zero mass and absent COM, and
            # the pinned kinematic segment is fixed link7 -> link8 first.
            virtual_link8=(m.link=='fr3_link8' and mass==0.0
                           and np.array_equal(com,np.zeros(3)))
            if not math.isfinite(mass) or not (virtual_link8 or .005<mass<20.0):
                raise ValueError('NOMINAL_G_MASS_INVALID:'+m.link)
            if np.max(np.abs(com))>0.75:
                raise ValueError('NOMINAL_G_COM_UNPLAUSIBLE:'+m.link)
        self.masses=tuple(masses)
        self.data_hash=hashlib.sha256(json.dumps({
          'links':[{'link':m.link,'mass_kg':float(m.mass_kg),
                    'com_link_m':list(map(float,m.com_link_m))} for m in masses],
          'gravity_m_s2':self.g},sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def link_transforms(self,q7):
        q=_finite_vec(q7,7,'NOMINAL_G_Q7')
        T=np.eye(4)
        out={}
        j=0
        for s in self.kin.segments:
            origin=local_frame(s.pos0_m,s.quat0_wxyz)
            motion=np.eye(4)
            if s.joint_type=='revolute':
                motion[:3,:3]=axis_angle_matrix(s.axis_joint,float(q[j])); j+=1
            T=T@origin@motion@np.linalg.inv(local_frame(s.pos1_m,s.quat1_wxyz))
            out[s.child]=T.copy()
        if j!=7 or set(out)!=set(LINKS):
            raise RuntimeError('NOMINAL_G_CHAIN_NOT_7R8_LINKS')
        return out

    def potential_joule(self,q7):
        poses=self.link_transforms(q7)
        return float(sum(m.mass_kg*self.g*(poses[m.link][:3,:3]@
                     _finite_vec(m.com_link_m,3,'COM')+poses[m.link][:3,3])[2]
                     for m in self.masses))

    def effort_nm(self,q7,eps=1e-5):
        q=_finite_vec(q7,7,'NOMINAL_G_Q7')
        if not (1e-6<=eps<=1e-4):raise ValueError('NOMINAL_G_EPS_INVALID')
        result=np.empty(7,dtype=float)
        for k in range(7):
            plus=q.copy();minus=q.copy();plus[k]+=eps;minus[k]-=eps
            result[k]=(self.potential_joule(plus)-self.potential_joule(minus))/(2*eps)
        if not np.isfinite(result).all():
            raise RuntimeError('NOMINAL_G_EFFORT_NONFINITE')
        return result


def _fixed_link8_verified(kin):
    """Trust only the pinned, previously USD-audited fixed-chain segment.

    The caller has already SHA-verified verified_nominal_chain.json in
    FormalStack.__init__; no online robot pose or episode truth is consulted.
    """
    if kin is None or not hasattr(kin,'segments') or len(kin.segments)!=8:
        return False
    last=kin.segments[-1]
    return (last.parent=='fr3_link7' and last.child=='fr3_link8'
            and last.joint_name=='fr3_joint8'
            and last.joint_type=='fixed')


def read_static_usd_masses(stage,kin,root='/World/envs/env_0/Robot'):
    """One-time read of nominal robot-design properties, not runtime state.

    The original reader rejected link8 even when it was only an unweighted
    fixed frame. Fail-closed exception: link8 mass must be unauthored or
    explicitly ZERO, COM must be unauthored, the pinned 7R+fixed chain must
    match, and the other 7 links
    must all have explicit valid masses and COM. A partially authored link8
    fails rather than silently replacing an unknown nonzero parameter.

    Does NOT assert the *effective PhysX rigid body* has zero mass. The source
    scene retains a gripper and an added peg collider; those may have effective
    masses not included in this simple 8-link arm nominal gravity model.
    Physics hold and torque budgets remain mandatory downstream.
    """
    from pxr import UsdPhysics
    masses=[]
    audit=[]
    for link in LINKS:
        prim=stage.GetPrimAtPath(root+'/'+link)
        if not prim.IsValid() or not prim.HasAPI(UsdPhysics.MassAPI):
            raise RuntimeError('NOMINAL_G_STATIC_USD_MASS_API_MISSING:'+link)
        ma=UsdPhysics.MassAPI(prim)
        mass_attr=ma.GetMassAttr();com_attr=ma.GetCenterOfMassAttr()
        has_mass=bool(mass_attr and mass_attr.HasAuthoredValueOpinion())
        has_com=bool(com_attr and com_attr.HasAuthoredValueOpinion())
        rec={'link':link,'mass_authored':has_mass,'com_authored':has_com,
             'source':'EXPLICIT_STATIC_USD'}
        # Some USD imports explicitly author zero link8 mass but leave its
        # irrelevant COM unauthored. This is equally a massless nominal frame;
        # positive authored mass with missing COM is *not* accepted.
        authored_zero_mass=(has_mass and mass_attr.Get() is not None
                            and float(mass_attr.Get())==0.0)
        if (link=='fr3_link8' and not has_com
                and (not has_mass or authored_zero_mass)):
            if not _fixed_link8_verified(kin):
                raise RuntimeError('NOMINAL_G_LINK8_VIRTUAL_FRAME_CHAIN_NOT_PROVEN')
            # This is a zero-potential-energy nominal frame, not guessed mass.
            rec['source']='MASSLESS_FIXED_FRAME_IN_PINNED_NOMINAL_CHAIN'
            rec['nominal_mass_kg']=0.0
            rec['physx_effective_mass_certified_zero']=False
            masses.append(StaticMass(link,0.0,(0.0,0.0,0.0)))
        else:
            if not has_mass or not has_com:
                raise RuntimeError('NOMINAL_G_INCOMPLETE_STATIC_MASS_COM:'+
                    link+':mass_authored='+str(has_mass)+':com_authored='+str(has_com))
            mass=mass_attr.Get();com=com_attr.Get()
            if mass is None or com is None:
                raise RuntimeError('NOMINAL_G_USD_MASS_OR_COM_NONE:'+link)
            xyz=_finite_vec([com[0],com[1],com[2]],3,'NOMINAL_G_COM')
            mass=float(mass)
            rec['nominal_mass_kg']=mass
            masses.append(StaticMass(link,mass,tuple(float(x) for x in xyz)))
        audit.append(rec)
    # Do not log scene pose, randomized mounts or hole truth.
    print('[PHASE1A_STATIC_MASS_PROVENANCE] '+json.dumps({
        'links':audit,
        'model_scope':'ARM_LINK1_TO_LINK8_ONLY',
        'tool_and_gripper_payload_included':False,
        'physx_mass_equivalence_claim':False,
        'not_a_physx_hold_validation':True,
    },sort_keys=True),flush=True)
    return tuple(masses)


def nominal_tool_tip_offset(nominal_down_link8,peg_length_m=0.04):
    """Physically authored peg extends from mounting origin along mount -Z.
    The mount rotation maps its local -Z to nominal_down. Hence tip=+L*down.
    Never read randomized mount offset for this nominal control geometry.
    """
    down=_finite_vec(nominal_down_link8,3,'NOMINAL_DOWN')
    if abs(np.linalg.norm(down)-1)>1e-5:
        raise ValueError('NOMINAL_DOWN_NOT_UNIT')
    if not math.isclose(float(peg_length_m),.04,abs_tol=1e-12):
        raise ValueError('PEG_LENGTH_NOT_FROZEN_40MM')
    return tuple((peg_length_m*down).tolist())


def validate_joint_ff(tau7,effort_limits7,max_fraction=0.75):
    tau=_finite_vec(tau7,7,'NOMINAL_G_EFFORT')
    lim=_finite_vec(effort_limits7,7,'NOMINAL_G_LIMIT')
    if not np.all(lim>0) or not (0.5<=max_fraction<=0.85):
        raise ValueError('NOMINAL_G_LIMIT_INVALID')
    if np.any(np.abs(tau)>max_fraction*lim):
        raise RuntimeError('NOMINAL_G_EFFORT_EXCEEDS_SAFETY_BUDGET')
    return tau
