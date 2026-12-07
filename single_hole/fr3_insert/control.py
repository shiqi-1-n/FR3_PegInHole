"""FR3 control: final E inference implementation."""
from __future__ import annotations

# Action Contract
from dataclasses import dataclass
import math
from typing import Sequence


def _vector(x: Sequence[float], n: int, label: str) -> tuple[float, ...]:
    a = tuple(float(v) for v in x)
    if len(a) != n or not all(math.isfinite(v) for v in a):
        raise ValueError(f"{label}_INVALID")
    return a


def _rotation_matrix(r):
    a = _vector([x for row in r for x in row], 9, 'ROTATION_MATRIX')
    m = (a[:3], a[3:6], a[6:9])
    for i in range(3):
        for j in range(3):
            dot = sum(m[k][i] * m[k][j] for k in range(3))
            if abs(dot-(1.0 if i == j else 0.0)) > 1e-4:
                raise ValueError('ROTATION_NOT_ORTHONORMAL')
    det = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
           - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
           + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    if abs(det-1.0)>1e-4:
        raise ValueError('ROTATION_DET_INVALID')
    return m


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _world_tilt(rx, ry):
    a,b = math.cos(rx), math.sin(rx)
    c,d = math.cos(ry), math.sin(ry)
    # World-fixed X / Y tilt; yaw command deliberately absent.
    return ((c, d*b, d*a), (0.0,a,-b), (-d,c*b,c*a))


def _tip_z(link8_xyz, link8_rot, nominal_tip_offset_link8):
    return link8_xyz[2] + sum(link8_rot[2][j]*nominal_tip_offset_link8[j] for j in range(3))


@dataclass(frozen=True)
class ActionConfig:
    # CANDIDATE limits must be validated by short Isaac Lab motion tests.
    max_xy_step_m: float
    max_z_step_m: float
    max_tilt_step_rad: float
    workspace_lower_B_m: tuple[float,float,float]
    workspace_upper_B_m: tuple[float,float,float]
    no_wrist_safe_nominal_tip_z_B_m: float  # environment-independent fixed geometry, no hole truth
    peg_radius_m: float = 0.010
    hole_radius_m: float = 0.0115
    insertion_target_m: float = 0.020
    clearance_reserve_m: float = 0.0003
    estimated_radial_uncertainty_m: float = 0.0003
    estimated_tilt_uncertainty_rad: float = math.radians(0.2)
    max_wrist_age_s: float = 0.20

    def __post_init__(self):
        for name in ('max_xy_step_m','max_z_step_m','max_tilt_step_rad','insertion_target_m','max_wrist_age_s'):
            if not (0 < getattr(self,name) < 10 and math.isfinite(getattr(self,name))):
                raise ValueError(f'{name}_INVALID')
        for name in ('clearance_reserve_m','estimated_radial_uncertainty_m','estimated_tilt_uncertainty_rad'):
            if not (0 <= getattr(self,name) < 1 and math.isfinite(getattr(self,name))):
                raise ValueError(f'{name}_INVALID')
        for name in ('workspace_lower_B_m','workspace_upper_B_m'):
            _vector(getattr(self,name),3,name)
        if any(a>=b for a,b in zip(self.workspace_lower_B_m,self.workspace_upper_B_m)):
            raise ValueError('WORKSPACE_BOUNDS_INVALID')
        if not (self.hole_radius_m > self.peg_radius_m > 0):
            raise ValueError('HOLE_PEG_RADII_INVALID')
        if not math.isfinite(self.no_wrist_safe_nominal_tip_z_B_m):
            raise ValueError('SAFE_NOMINAL_TIP_FLOOR_INVALID')
        if self.clearance_reserve_m >= self.hole_radius_m-self.peg_radius_m:
            raise ValueError('CLEARANCE_RESERVE_TOO_LARGE')


@dataclass(frozen=True)
class LegalMotionInputs:
    # Must be produced by allowed q/dq + NOMINAL robot FK, not PhysX actor state.
    nominal_link8_pos_B_m: tuple[float,float,float]
    nominal_link8_rot_B: tuple[tuple[float,float,float], ...]
    fixed_nominal_tip_offset_link8_m: tuple[float,float,float]
    wrist_relative_valid: bool
    wrist_relative_age_s: float
    wrist_estimated_radial_m: float
    wrist_estimated_tilt_rad: float
    # Actor/guard input must NOT include truth hole position, mount perturbation,
    # actual peg tip, or privileged contact geometry.


@dataclass(frozen=True)
class MotionProposal:
    position_B_m: tuple[float,float,float]
    rotation_B: tuple[tuple[float,float,float], ...]
    raw_action_5d: tuple[float,float,float,float,float]
    clipped_action_5d: tuple[float,float,float,float,float]
    reason: str
    contact_descent_allowed: bool


def propose_motion(raw_action_5d, inp: LegalMotionInputs, c:ActionConfig)->MotionProposal:
    raw=_vector(raw_action_5d, 5, 'PPO_ACTION5')
    pos=_vector(inp.nominal_link8_pos_B_m,3,'NOMINAL_LINK8_POSITION')
    rot=_rotation_matrix(inp.nominal_link8_rot_B)
    tip_local=_vector(inp.fixed_nominal_tip_offset_link8_m,3,'FIXED_NOMINAL_TIP_OFFSET')
    clipped=tuple(min(1.,max(-1.,v)) for v in raw)
    dp=(clipped[0]*c.max_xy_step_m,clipped[1]*c.max_xy_step_m,clipped[2]*c.max_z_step_m)
    x=tuple(pos[i]+dp[i] for i in range(3))
    # IK must later check joint velocity, reachability, singularity and limits.
    if any(not (c.workspace_lower_B_m[i] <= x[i] <= c.workspace_upper_B_m[i]) for i in range(3)):
        return MotionProposal(pos,rot,raw,clipped,'WORKSPACE_TARGET_REJECTED',False)
    r2=_matmul(_world_tilt(clipped[3]*c.max_tilt_step_rad,
                             clipped[4]*c.max_tilt_step_rad),rot)
    # Simulation exploration: no perfect-alignment / missing-wrist veto.
    # Fixed nominal tool travel floor only, not a per-episode measured hole.
    # Keep the coarse downward orientation within a 12-degree design cone.
    tool_norm=math.sqrt(sum(v*v for v in tip_local))
    if tool_norm<=1e-9: raise ValueError('NOMINAL_TOOL_ZERO')
    def down_cos(r): return -sum(r[2][j]*tip_local[j] for j in range(3))/tool_norm
    if down_cos(r2)<math.cos(math.radians(12.)) and down_cos(r2)<down_cos(rot):
        r2=rot
    current_tip_z=_tip_z(pos,rot,tip_local)
    floor=min(current_tip_z,c.no_wrist_safe_nominal_tip_z_B_m)
    limited=False
    if _tip_z(x,r2,tip_local)<floor-1e-10:
        # Suppress only unsafe tilt / vertical component; retain XY request.
        r2=rot
        z=max(x[2],floor-sum(r2[2][j]*tip_local[j] for j in range(3)))
        x=(x[0],x[1],z)
        limited=True
    if any(not (c.workspace_lower_B_m[i] <= x[i] <= c.workspace_upper_B_m[i]) for i in range(3)):
        return MotionProposal(pos,rot,raw,clipped,'WORKSPACE_TARGET_REJECTED',False)
    return MotionProposal(x,r2,raw,clipped,
        'STATIC_FLOOR_Z_CLIPPED' if limited else 'ACCEPTED',
        _tip_z(x,r2,tip_local)<current_tip_z-1e-10)

# Contact Entry Contract
# -*- coding: utf-8 -*-

# 单位严格采用 SI：米、弧度、秒、牛顿。
# 径向值 0.55mm/倾角 1° 是首次保守候选，不能宣称已认证最优。
MAX_WRIST_RADIAL_M=0.00055
MAX_WRIST_TILT_RAD=math.radians(1.)
MAX_WRIST_AGE_S=0.20
MAX_WALL_FORCE_N=10.0
MAX_NET_FORCE_N=10.0
MAX_BOTTOM_FORCE_N=0.5


def contact_gate(*,valid:bool,fresh:bool,age_s:float,radial_m:float,tilt_rad:float):
    """任何缺少新鲜观测、对准不足均拒绝接触授权。"""
    if not valid or not fresh:return False,'WristInvalidOrStale'
    if not all(math.isfinite(float(x)) for x in (age_s,radial_m,tilt_rad)):
        return False,'NonFinite'
    if not 0 <= age_s <= MAX_WRIST_AGE_S:return False,'Age'
    if not 0 <= radial_m <= MAX_WRIST_RADIAL_M:return False,'Radial'
    if not 0 <= tilt_rad <= MAX_WRIST_TILT_RAD:return False,'Tilt'
    # 20mm 长程中心线扫掠保守几何：含 0.3mm径向不确定度、0.2°倾角不确定度、0.3mm留量。
    sweep=(radial_m+.0003)+.020*math.tan(tilt_rad+math.radians(.2))
    if sweep >= .0015-.0003:return False,'SweptClearance'
    return True,'StrictWristPermitted'


def postphysics_contact_abort(forces:dict):
    """仅用于仿真训练 MDP 的失败终止，不产生控制动作。"""
    if not isinstance(forces,dict) or forces.get('sample_is_valid') is not True:
        return 'CONTACT_FORCE_SAMPLE_INVALID'
    names=('wall_force_N','bottom_force_N','net_force_N')
    try: vals=[float(forces[k]) for k in names]
    except (KeyError,TypeError,ValueError):return 'CONTACT_FORCE_SHAPE_INVALID'
    if not all(math.isfinite(x) and x>=0 for x in vals):return 'CONTACT_FORCE_NONFINITE'
    if vals[1] >= MAX_BOTTOM_FORCE_N:return 'CONTACT_BOTTOM_FORCE_ABORT'
    if vals[0] >= MAX_WALL_FORCE_N or vals[2]>=MAX_NET_FORCE_N:
        return 'CONTACT_FORCE_ABORT'
    return None
