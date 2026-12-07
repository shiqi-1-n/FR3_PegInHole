"""FR3 kinematics: final E inference implementation."""
from __future__ import annotations

# Nominal Fr3 Kinematics
from dataclasses import dataclass
import math
import numpy as np

ARM_NAMES=tuple(f'fr3_joint{i}' for i in range(1,8))

def rigid(R=None,p=None):
    T=np.eye(4,dtype=float)
    if R is not None: T[:3,:3]=np.asarray(R,dtype=float)
    if p is not None: T[:3,3]=np.asarray(p,dtype=float)
    return T

def quat_rot(wxyz):
    w,x,y,z=np.asarray(wxyz,dtype=float)
    norm=np.linalg.norm([w,x,y,z])
    if not np.isfinite(norm) or norm < 1e-10: raise ValueError('QUATERNION_INVALID')
    w,x,y,z=np.array([w,x,y,z])/norm
    return np.array([
        [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=float)

def local_frame(p_m,q_wxyz):
    return rigid(quat_rot(q_wxyz),p_m)

def axis_angle_matrix(axis,q):
    axis=np.asarray(axis,dtype=float)
    if axis.shape!=(3,) or not np.isfinite(axis).all(): raise ValueError('AXIS_INVALID')
    n=np.linalg.norm(axis)
    if n<1e-8: raise ValueError('AXIS_ZERO')
    axis/=n
    K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3)+math.sin(q)*K+(1-math.cos(q))*(K@K)

@dataclass(frozen=True)
class Segment:
    parent: str
    child: str
    joint_name: str
    joint_type: str
    pos0_m: tuple[float,float,float]
    quat0_wxyz: tuple[float,float,float,float]
    pos1_m: tuple[float,float,float]
    quat1_wxyz: tuple[float,float,float,float]
    axis_joint: tuple[float,float,float]
    @classmethod
    def from_dict(cls,d):
        return cls(**{k:d[k] for k in cls.__dataclass_fields__})

class NominalFR3Model:
    """Pure q7 -> fixed-base link8 pose, analytic geometric Jacobian."""
    def __init__(self, spec, soft_limits7):
        if spec.get('root')!='fr3_link0' or spec.get('tip')!='fr3_link8':
            raise ValueError('UNVERIFIED_KINEMATIC_CHAIN_ROOT_OR_TIP')
        self.segments=[Segment.from_dict(s) for s in spec['segments']]
        if not self.segments: raise ValueError('KINEMATIC_CHAIN_EMPTY')
        node='fr3_link0'
        names=[]
        for segment in self.segments:
            if segment.parent!=node: raise ValueError('KINEMATIC_CHAIN_DISCONNECTED')
            if segment.joint_type not in ('revolute','fixed'): raise ValueError('KINEMATIC_JOINT_UNSUPPORTED')
            node=segment.child
            if segment.joint_type=='revolute': names.append(segment.joint_name)
        if node!='fr3_link8' or tuple(names)!=ARM_NAMES:
            raise ValueError(f'KINEMATIC_CHAIN_7R_MISMATCH:{names} => {node}')
        self._limits=np.asarray(soft_limits7,dtype=float)
        if self._limits.shape!=(7,2) or not np.isfinite(self._limits).all() or np.any(self._limits[:,0]>=self._limits[:,1]):
            raise ValueError('KINEMATIC_LIMITS_INVALID')
    def soft_limits7(self):
        return self._limits.copy()
    def _forward(self,q7,compute_jac=False):
        q=np.asarray(q7,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all(): raise ValueError('Q7_INVALID')
        T=np.eye(4)
        joint_axes=[];joint_origins=[];index=0
        for s in self.segments:
            joint0=T@local_frame(s.pos0_m,s.quat0_wxyz)
            motion=np.eye(4)
            if s.joint_type=='revolute':
                a=np.asarray(s.axis_joint,dtype=float)
                if np.linalg.norm(a)<1e-10:raise ValueError('ZERO_REVOLUTE_AXIS')
                a=a/np.linalg.norm(a)
                joint_axes.append(joint0[:3,:3]@a)
                joint_origins.append(joint0[:3,3].copy())
                motion[:3,:3]=axis_angle_matrix(a,float(q[index]));index+=1
            T=joint0@motion@np.linalg.inv(local_frame(s.pos1_m,s.quat1_wxyz))
        if not compute_jac:return T
        J=np.zeros((6,7));end=T[:3,3]
        for i,(p,a) in enumerate(zip(joint_origins,joint_axes)):
            J[:3,i]=np.cross(a,end-p)
            J[3:,i]=a
        return T,J
    def fk_link8_B(self,q7):
        T=self._forward(q7)
        return T[:3,3].copy(),T[:3,:3].copy()
    def jac_link8_B(self,q7):
        return self._forward(q7,True)[1]
    def pose_matrix(self,q7):
        return self._forward(q7)


def jacobian_finite_difference_error(model, q7, eps=1e-6):
    """Independent numeric FK derivative check. No physics involved."""
    q=np.asarray(q7,dtype=float)
    J=model.jac_link8_B(q)
    max_linear=max_angular=0.
    for i in range(7):
        qp=q.copy();qm=q.copy();qp[i]+=eps;qm[i]-=eps
        pp,Rp=model.fk_link8_B(qp);pm,Rm=model.fk_link8_B(qm)
        dpos=(pp-pm)/(2*eps)
        domega=(Rp@Rm.T-(Rp@Rm.T).T)/(4*eps)
        dw=np.array([domega[2,1],domega[0,2],domega[1,0]])
        max_linear=max(max_linear,float(np.max(np.abs(dpos-J[:3,i]))))
        max_angular=max(max_angular,float(np.max(np.abs(dw-J[3:,i]))))
    return {'max_linear_m_per_rad':max_linear,'max_angular_rad_per_rad':max_angular}

# Nominal Ik Bridge
from typing import Protocol
from fr3_insert.control import ActionConfig
from fr3_insert.control import LegalMotionInputs
from fr3_insert.control import propose_motion

class KinematicModelProtocol(Protocol):
    # These methods MUST compute nominal model FK / Jacobian from encoder q only.
    def fk_link8_B(self, q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    def jac_link8_B(self, q7: np.ndarray) -> np.ndarray: ...
    def soft_limits7(self) -> np.ndarray: ...

@dataclass(frozen=True)
class IKConfig:
    max_joint_step_rad: float
    soft_limit_margin_rad: float
    damping: float
    max_position_error_m: float
    max_tilt_error_rad: float
    max_condition_number: float
    def __post_init__(self):
        vals = (self.max_joint_step_rad,self.soft_limit_margin_rad,self.damping,
                self.max_position_error_m,self.max_tilt_error_rad,self.max_condition_number)
        if not all(np.isfinite(x) and x > 0 for x in vals):
            raise ValueError('IK_CONFIG_INVALID')

@dataclass(frozen=True)
class JointDecision:
    status: str
    q_current: tuple[float,...]
    q_target: tuple[float,...]
    raw_action_5d: tuple[float,...]
    clipped_action_5d: tuple[float,...]
    motion_reason: str
    max_abs_joint_step_rad: float
    contact_descent_allowed: bool

def _q(v, n, name):
    arr=np.asarray(v,dtype=float)
    if arr.shape!=(n,) or not np.isfinite(arr).all():
        raise ValueError(f'{name}_INVALID')
    return arr

def _rotation(R):
    R=np.asarray(R,dtype=float)
    if R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<0.999:
        raise ValueError('NOMINAL_FK_ROT_INVALID')
    return R

def _freeze(v):
    return tuple(float(x) for x in v)

def solve_action5_to_joints(action5, q7, model:KinematicModelProtocol,
                            action_cfg:ActionConfig, ik_cfg:IKConfig,
                            *, tip_offset_link8_m,
                            wrist_relative_valid=False,
                            wrist_relative_age_s=float('inf'),
                            wrist_estimated_radial_m=float('nan'),
                            wrist_estimated_tilt_rad=float('nan')) -> JointDecision:
    """One control decision; never evaluates reward/truth, never sends a robot command.

    Nominal Jacobian rows 0:3 are d(link8 position in B)/dq [m/rad],
    rows 3:6 are angular velocity in B [rad/rad]. Only angular X/Y are used.
    """
    q=_q(q7,7,'Q7')
    pos, rot=model.fk_link8_B(q.copy())
    pos=_q(pos,3,'NOMINAL_FK_POSITION'); rot=_rotation(rot)
    limits=np.asarray(model.soft_limits7(),dtype=float)
    if limits.shape!=(7,2) or not np.isfinite(limits).all() or not np.all(limits[:,1]>limits[:,0]):
        raise ValueError('JOINT_LIMITS_INVALID')
    if not np.all(q>=limits[:,0]-1e-7) or not np.all(q<=limits[:,1]+1e-7):
        raise ValueError('Q_OUTSIDE_SOFT_LIMITS')
    inp=LegalMotionInputs(
        nominal_link8_pos_B_m=_freeze(pos),
        nominal_link8_rot_B=tuple(_freeze(row) for row in rot),
        fixed_nominal_tip_offset_link8_m=_freeze(_q(tip_offset_link8_m,3,'TIP_OFFSET')),
        wrist_relative_valid=bool(wrist_relative_valid),
        wrist_relative_age_s=float(wrist_relative_age_s),
        wrist_estimated_radial_m=float(wrist_estimated_radial_m),
        wrist_estimated_tilt_rad=float(wrist_estimated_tilt_rad),
    )
    motion=propose_motion(action5,inp,action_cfg)
    raw=motion.raw_action_5d; clipped=motion.clipped_action_5d
    def halt(status):
        return JointDecision(status,_freeze(q),_freeze(q),raw,clipped,motion.reason,0.0,False)
    if motion.reason not in ('ACCEPTED','SAFE_UPWARD_RETREAT_ONLY','STATIC_FLOOR_Z_CLIPPED'):
        return halt('SAFETY_HOLD')
    target=np.asarray(motion.position_B_m,dtype=float)
    Rt=np.asarray(motion.rotation_B,dtype=float)
    error_translation=target-pos
    delta_R=Rt@rot.T
    # First-order world-axis orientation error; no yaw action is solicited.
    error_omega=0.5*np.array([delta_R[2,1]-delta_R[1,2],
                              delta_R[0,2]-delta_R[2,0],
                              delta_R[1,0]-delta_R[0,1]])
    err=np.r_[error_translation,error_omega[:2]]
    if np.linalg.norm(error_translation)>ik_cfg.max_position_error_m or np.linalg.norm(error_omega[:2])>ik_cfg.max_tilt_error_rad:
        return halt('CARTESIAN_COMMAND_TOO_LARGE')
    if np.linalg.norm(err)<1e-12:
        return halt('ZERO_MOTION')
    J=np.asarray(model.jac_link8_B(q.copy()),dtype=float)
    if J.shape!=(6,7) or not np.isfinite(J).all():
        raise ValueError('NOMINAL_JACOBIAN_INVALID')
    J5=J[[0,1,2,3,4],:]
    singular=np.linalg.svd(J5,compute_uv=False)
    if singular[-1]<1e-8 or singular[0]/singular[-1]>ik_cfg.max_condition_number:
        return halt('NOMINAL_IK_SINGULAR_HOLD')
    # DLS, limited q step; host validates q-derived model and actuator dynamics.
    step=J5.T@np.linalg.solve(J5@J5.T+ik_cfg.damping**2*np.eye(5),err)
    step=np.clip(step,-ik_cfg.max_joint_step_rad,ik_cfg.max_joint_step_rad)
    new=q+step
    lo=limits[:,0]+ik_cfg.soft_limit_margin_rad
    hi=limits[:,1]-ik_cfg.soft_limit_margin_rad
    if np.any(lo>hi) or np.any(new<lo) or np.any(new>hi):
        return halt('JOINT_SOFT_LIMIT_HOLD')
    if not np.isfinite(new).all():
        raise ValueError('IK_OUTPUT_NONFINITE')
    # Recheck the predicted nominal endpoint after DLS approximation. No
    # simulator geometry or per-episode pose enters this fixed workspace test.
    pn,rn=model.fk_link8_B(new.copy())
    tip_local=np.asarray(tip_offset_link8_m,dtype=float)
    floor=min(float((pos+rot@tip_local)[2]),action_cfg.no_wrist_safe_nominal_tip_z_B_m)
    if float((pn+rn@tip_local)[2])<floor-0.00005:
        return halt('NOMINAL_IK_FLOOR_HOLD')
    if np.any(pn<np.asarray(action_cfg.workspace_lower_B_m)-.00005) or np.any(pn>np.asarray(action_cfg.workspace_upper_B_m)+.00005):
        return halt('NOMINAL_IK_WORKSPACE_HOLD')
    return JointDecision('JOINT_TARGET_READY',_freeze(q),_freeze(new),raw,clipped,
                         motion.reason,float(np.max(np.abs(step))),bool(motion.contact_descent_allowed))

# Phase1A Nominal Gravity
import hashlib
import json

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
