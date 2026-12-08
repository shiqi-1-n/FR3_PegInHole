"""Legally bounded 5D PPO motion -> nominal 7D joint target; no simulator imports.

The caller must supply q-derived nominal FK/Jacobian in base B coordinates.
A simulator-body Jacobian or ground-truth flange pose is NOT a valid provider.
This is a mathematical bridge, not a validated FR3 kinematic calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
import numpy as np
from action_contract import ActionConfig, LegalMotionInputs, propose_motion

class NominalFR3Model(Protocol):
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

def solve_action5_to_joints(action5, q7, model:NominalFR3Model,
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
