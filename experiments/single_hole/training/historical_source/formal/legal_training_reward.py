"""Strict sensor-only PPO reward. Inputs: actual legal packed 54D observation + nominal
FK output (tool design only), encoder safety, raw actor action and guard status.
No hidden pose/contact fields, simulator imports, seeds or privileged labels.
All distances SI. The nominal tip is used for coarse approach ONLY, never
credited as actual peg insertion. Visual success is a training candidate only.
"""
from dataclasses import dataclass
from active_visual_features import OBS_DIM
import math
import numpy as np

FIXED_HOME_Q7=(0.,-0.16696197186014136,0.,-2.17090978948831,0.,2.003939680915107,0.)
HORIZON=360

@dataclass(frozen=True)
class LegalScore:
    terms: dict
    done: bool
    candidate: bool
    unsafe: bool
    reason: str
    estimated_depth_m: float | None
    hold_steps: int
    radial_m: float | None
    tilt_rad: float | None

    @property
    def reward(self): return float(sum(self.terms.values()))


def band_score(d, scales):
    # bounded multiscale distance score (Factory-inspired, not same coefficients)
    return sum(1/(1+(d/s)**2) for s in scales)/len(scales)

class LegalReward:
    def __init__(self): self.reset()
    def reset(self):
        self.steps=0; self.hold=0; self.last_action=None
        self.ever_coarse=False;self.ever_wrist=False
    def step(self, obs54, *, nominal_tip_B_m, nominal_axis_B, raw_action5, motion_status, unsafe=False):
        x=np.asarray(obs54,dtype=float); p=np.asarray(nominal_tip_B_m,dtype=float)
        a=np.asarray(nominal_axis_B,dtype=float); act=np.asarray(raw_action5,dtype=float)
        if (x.shape!=(OBS_DIM,) or p.shape!=(3,) or a.shape!=(3,) or act.shape!=(5,) or
            not all(np.isfinite(v).all() for v in (x,p,a,act))):
            raise ValueError('LEGAL_REWARD_INVALID')
        self.steps+=1
        ob=bool(x[32]>.5 and x[40]>.5)
        wrist=bool(np.all(x[33:36]>.5) and x[41]>.5)
        coarse=None; depth=None; radial=None; tilt=None
        if ob:
            # RGB-D estimated opening in B; nominal tool ignores unknown mount.
            hole=x[14:17]*.1
            coarse=float(np.linalg.norm((hole-p)[:2]))
        if wrist:
            rel=x[17:20]*.04; peg_axis=x[23:26]; hole_axis=x[29:32]
            if min(np.linalg.norm(peg_axis),np.linalg.norm(hole_axis))<.9:
                wrist=False
            else:
                hole_axis=hole_axis/np.linalg.norm(hole_axis)
                peg_axis=peg_axis/np.linalg.norm(peg_axis)
                s=float(rel@hole_axis); depth=-s
                lateral=rel-s*hole_axis
                radial=float(np.linalg.norm(lateral))
                tilt=float(np.arccos(np.clip(peg_axis@hole_axis,-1,1)))
        # Coarse shaping remains available with oblique camera. In wrist-valid
        # states use precision keypoint pair distance and measured axis.
        err=radial if radial is not None else coarse
        align=band_score(err,(.025,.008,.002)) if err is not None else 0.
        fine=0.
        if radial is not None:
            # Conservative two-keypoint envelope: tip and 20mm along peg axis.
            kdist=radial+.020*math.sin(min(tilt,math.pi/2))
            fine=band_score(kdist,(.006,.002,.0007))
        elif coarse is not None:
            # Coarse score only; no fabricated sub-mm estimate.
            fine=.25*band_score(coarse,(.010,.003))
        # Reward safe approach without requiring an exact alignment gate.
        # Without wrist depth only evaluate above-opening approach down to 6mm.
        # Never grant actual insertion credit from nominal FK.
        approach=0.
        if depth is not None:
            approach=math.exp(-max(-depth,0.)/.015)
        elif ob:
            nominal_gap=float(p[2]-hole[2])
            approach=math.exp(-max(nominal_gap,.006)/.015)
        # Descent toward an opening is valuable only when roughly aligned.
        approach*=align
        insertion=0.
        if depth is not None and radial is not None and tilt is not None:
            insertion=float(np.clip(depth/.020,0,1))*fine
        # All ordinary state terms are costs. Zero depth reward is not a claim
        # of insertion; positive depth bonus only arises from visual evidence.
        terms={'step_cost':-.002,'coarse_alignment':-.035*(1-align),
               'fine_alignment':-.025*(1-fine),'approach':-.025*(1-approach),
               'insertion_baseline_cost':-.06,'visual_insertion':.06*insertion,
               'action_cost':-.001*float(np.mean(act**2)),
               'action_change':0. if self.last_action is None else -.001*float(np.mean((act-self.last_action)**2)),
               'safety_hold':-.015 if motion_status not in ('JOINT_TARGET_READY','ZERO_MOTION') else 0.,
               'sensor_loss':-.005 if not (ob or wrist) else 0.,'terminal':0.}
        # One-time discovery reward is tied to a genuinely valid RGB-D
        # geometry estimate, never raw BLUE area or scene truth.
        terms['first_coarse_acquisition'] = .12 if ob and not self.ever_coarse else 0.
        terms['first_wrist_acquisition'] = .18 if wrist and not self.ever_wrist else 0.
        self.ever_coarse = self.ever_coarse or ob
        self.ever_wrist = self.ever_wrist or wrist

        self.last_action=act.copy()
        speed=float(np.max(np.abs(x[7:14])))
        if (not unsafe and depth is not None and .018<=depth<=.023 and
            radial<=.0008 and tilt<=math.radians(1.5) and speed<=.03):
            self.hold+=1
        else: self.hold=0
        candidate=self.hold>=4
        timed_out=self.steps>=HORIZON
        if unsafe: terms['terminal']=-2.; reason='ENCODER_SAFETY_STOP'
        elif candidate: terms['terminal']=3.;reason='VISUAL_INSERTION_CANDIDATE'
        elif timed_out: terms['terminal']=-1.;reason='TASK_HORIZON_FAILURE'
        else: reason='RUNNING'
        return LegalScore(terms,bool(unsafe or candidate or timed_out),bool(candidate and not unsafe),bool(unsafe),reason,depth,self.hold,radial,tilt)
