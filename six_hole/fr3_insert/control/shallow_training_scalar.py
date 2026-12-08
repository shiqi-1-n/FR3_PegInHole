"""Stage1 retention and Stage2A alignment-aware training-only scalar shaping.

No hidden hole or peg pose enters Actor/Critic/IK; private post-PhysX scalar
feedback is permitted only in this isolated experimental reward path.
No artificial 1mm milestone or gate is used for training termination.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

# Task geometry (20mm peg, 23mm hole): ideal radial clearance 1.5mm.
RADIAL_CLEARANCE_M = (0.023-0.020)/2
# Stage1 uses original signed progress. Stage2A uses a joint potential and descent cost.
DEPTH_DELTA_COEF = 120.0
RADIAL_DELTA_COEF = 25.0
# State cost saturates smoothly. At e=clearance, cost is -0.001 per step.
# This is reward shaping, NOT an action veto nor a task success threshold.
RADIAL_OCCUPANCY_MAX_COST = 0.002
STEP_DELTA_CLIP_M = 0.0005

@dataclass(frozen=True)
class ShallowFeedback:
    depth_delta_reward: float
    radial_delta_reward: float
    radial_occupancy_reward: float
    clearance_weight: float
    milestone_reached: bool
    misaligned_descent_cost: float = 0.0

class TrainingScalarShaper:
    def __init__(self, alignment_aware=False):
        self.alignment_aware=alignment_aware
        self.reset()
    def reset(self):
        self.prev_depth=None
        self.prev_radial=None
        self.prev_tilt=None
    def prime(self,depth,radial,tilt):
        self.prev_depth=float(depth); self.prev_radial=float(radial); self.prev_tilt=float(tilt)
    @staticmethod
    def effective_error(radial,tilt):
        return radial+.020*math.tan(min(abs(tilt),math.pi/3))
    @staticmethod
    def alignment_score(e):
        return 1.0/(1.0+(e/.0009)**4)
    @classmethod
    def depth_potential(cls,d,e):
        return DEPTH_DELTA_COEF*(max(-.010,min(.020,d))+.010)*cls.alignment_score(e)
    def step(self,depth_m,radial_m,*,unsafe=False,force=None,tilt_rad=0.):
        depth=float(depth_m);radial=float(radial_m);tilt=float(tilt_rad)
        if not math.isfinite(tilt):raise ValueError('INVALID_TILT')
        if not (math.isfinite(depth) and math.isfinite(radial) and radial>=0):
            raise ValueError('INVALID_PRIVATE_TRAINING_GEOMETRY')
        if not isinstance(force,dict) or not force.get('sample_is_valid'):
            raise ValueError('INVALID_PHYSX_CONTACT_FORCE')
        for name in ('wall_force_N','bottom_force_N','net_force_N'):
            if not math.isfinite(float(force.get(name,0))):
                raise ValueError('NONFINITE_PHYSX_FORCE')
        # Smooth alignment occupancy cost; no longer multiplies axial progress.
        # This never blocks insertion commands.  e=c -> score=0.5.
        normalized=radial/RADIAL_CLEARANCE_M
        score=1.0/(1.0+normalized*normalized)
        occupancy=-RADIAL_OCCUPANCY_MAX_COST*(1.0-score)
        depth_reward=radial_reward=0.0
        if self.prev_depth is not None:
            dz=max(-STEP_DELTA_CLIP_M,min(STEP_DELTA_CLIP_M,min(depth,.020)-min(self.prev_depth,.020)))
            de=max(-STEP_DELTA_CLIP_M,min(STEP_DELTA_CLIP_M,self.prev_radial-radial))
            depth_reward=DEPTH_DELTA_COEF*dz
            radial_reward=RADIAL_DELTA_COEF*de
        misaligned_cost=0.
        if self.alignment_aware:
            e=self.effective_error(radial,tilt);score=self.alignment_score(e)
            occupancy=-RADIAL_OCCUPANCY_MAX_COST*(1-score)
            if self.prev_depth is not None and self.prev_tilt is not None:
                pe=self.effective_error(self.prev_radial,self.prev_tilt)
                depth_reward=self.depth_potential(depth,e)-self.depth_potential(self.prev_depth,pe)
                # 1 mm of effective-error reduction earns 1 reward unit.
                radial_reward=1000.*(pe-e)
                # Penalize actual downward travel with insufficient swept clearance.
                # Not an action mask: reward only, evaluated after physics.
                dd=max(0.,min(depth,.020)-min(self.prev_depth,.020))
                misaligned_cost=-DEPTH_DELTA_COEF*dd*(1-score)
        self.prime(depth,radial,tilt)
        # Not a surrogate success criterion; no threshold-based termination.
        return ShallowFeedback(depth_reward,radial_reward,occupancy,score,False,misaligned_cost)
