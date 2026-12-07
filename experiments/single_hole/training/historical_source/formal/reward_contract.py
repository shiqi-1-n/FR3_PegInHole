"""PRIVILEGED TRAINING REWARD / EVALUATION ONLY.

MUST NEVER be imported by policy-observation or action-execution modules.
Inputs are supplied by separate scoring/physics audit; not by the actor.
All reward scales and success tolerances below are CANDIDATES pending PhysX tests.
"""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrivilegedPhysicsState:
    radial_error_m: float
    axial_gap_m: float             # >0 above entrance; <0 under entrance plane
    axis_tilt_rad: float
    entry_center_offset_m: float   # axis intersection with entrance plane
    physical_insertion_depth_m: float
    physics_valid: bool
    collision_response_audited: bool
    severe_collision: bool
    bottom_collision: bool
    wall_penetration_m: float


@dataclass(frozen=True)
class RewardConfig:
    gamma: float = 0.99
    radial_scale_m: float = 0.025
    gap_scale_m: float = 0.03
    tilt_scale_rad: float = math.radians(3.)
    safe_standoff_m: float = 0.025
    insertion_goal_m: float = 0.020
    peg_radius_m: float = 0.010
    hole_radius_m: float = 0.0115
    clearance_margin_m: float = 0.0003
    penetration_limit_m: float = 0.0001
    hold_steps: int = 4
    success_bonus: float = 10.0
    failure_penalty: float = 10.0
    per_step_cost: float = 0.005
    # No tuning on holdout set. Candidates, not validated training reward.

    def __post_init__(self):
        if not 0 < self.gamma <= 1: raise ValueError('GAMMA_INVALID')
        for key in ('radial_scale_m','gap_scale_m','tilt_scale_rad','insertion_goal_m'):
            if getattr(self,key) <= 0: raise ValueError(key+'_INVALID')
        if not 0 < self.peg_radius_m < self.hole_radius_m: raise ValueError('GEOMETRY_INVALID')
        if self.hold_steps < 1: raise ValueError('HOLD_INVALID')
        if self.clearance_margin_m < 0 or self.clearance_margin_m >= self.hole_radius_m-self.peg_radius_m:
            raise ValueError('CLEARANCE_MARGIN_INVALID')


def _positive_potential(s:PrivilegedPhysicsState,c:RewardConfig):
    """Positive bounded potential means staying still cannot earn shaped rewards."""
    return (math.exp(-s.radial_error_m/c.radial_scale_m)
            + 0.35*math.exp(-abs(s.axial_gap_m-c.safe_standoff_m)/c.gap_scale_m)
            + 0.25*math.exp(-s.axis_tilt_rad/c.tilt_scale_rad)
            + 0.5*max(0.,min(1.,s.physical_insertion_depth_m/c.insertion_goal_m)))


def verified_geometry_and_physics(s:PrivilegedPhysicsState,c:RewardConfig):
    if not (s.physics_valid and s.collision_response_audited): return False
    if s.severe_collision or s.bottom_collision: return False
    if s.wall_penetration_m > c.penetration_limit_m: return False
    if s.physical_insertion_depth_m < c.insertion_goal_m: return False
    if s.axis_tilt_rad < 0 or s.axis_tilt_rad >= math.pi/2: return False
    return (s.entry_center_offset_m+s.physical_insertion_depth_m*math.tan(s.axis_tilt_rad)
            < c.hole_radius_m-c.peg_radius_m-c.clearance_margin_m)


class PrivilegedRewardTracker:
    def __init__(self,c:RewardConfig):
        self.config=c
        self.reset()

    def reset(self):
        self.last=None
        self.hold=0
        self.terminal=False

    def step(self,s:PrivilegedPhysicsState,*, timeout=False):
        if self.terminal: raise RuntimeError('REWARD_AFTER_TERMINAL_RESET_REQUIRED')
        values=(s.radial_error_m,s.axial_gap_m,s.axis_tilt_rad,
                s.entry_center_offset_m,s.physical_insertion_depth_m,s.wall_penetration_m)
        if any(not math.isfinite(x) for x in values):
            self.terminal=True
            return {'reward':-self.config.failure_penalty, 'done':True, 'success':False,
                    'reason':'NONFINITE_PHYSICS'}
        if min(s.radial_error_m,s.axis_tilt_rad,s.entry_center_offset_m,
               s.physical_insertion_depth_m,s.wall_penetration_m)<0:
            # Physical insertion depth is a nonnegative penetration measure; zero above entrance.
            self.terminal=True
            return {'reward':-self.config.failure_penalty,'done':True,'success':False,
                    'reason':'INVALID_PHYSICS_FIELD'}
        c=self.config
        if not s.physics_valid or s.severe_collision or s.bottom_collision or s.wall_penetration_m>c.penetration_limit_m:
            self.terminal=True
            return {'reward':-c.failure_penalty,'done':True,'success':False,
                    'reason':'PHYSICS_OR_COLLISION_FAILURE'}
        self.hold = self.hold+1 if verified_geometry_and_physics(s,c) else 0
        success=self.hold>=c.hold_steps
        if self.last is None: shaped=0.
        else: shaped=c.gamma*_positive_potential(s,c)-_positive_potential(self.last,c)
        self.last=s
        reward=shaped-c.per_step_cost
        if success:
            reward+=c.success_bonus
        if timeout and not success:
            reward-=c.failure_penalty
        self.terminal=bool(success or timeout)
        return {'reward':float(reward),'done':self.terminal,'success':bool(success),
                'hold_steps':self.hold,
                'reason':'SUCCESS' if success else ('TIMEOUT' if timeout else 'CONTINUE')}
