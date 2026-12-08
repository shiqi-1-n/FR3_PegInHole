"""Nominal 7-DOF FR3 kinematics from *frozen static USD joint frames*.

No simulator or dynamic world pose imports. Input is a robot-only kinematic
spec exported from USD joint definitions, plus measured joint encoder q7.
This module must never ingest oracle peg/hole poses or PhysX Jacobians.
B = robot fr3_link0 link frame.  End = fr3_link8 link frame.
"""
from __future__ import annotations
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
