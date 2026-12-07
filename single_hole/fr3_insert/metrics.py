"""FR3 metrics: final E inference implementation."""
from __future__ import annotations

# Private Geometry Feedback
import numpy as np
TARGET_M=.020
HOLD_STEPS=4
R_PEG=.010; R_HOLE=.0115

def geometry(tip,axis,hole):
    t,a,c=map(lambda v:np.asarray(v,float),(tip,axis,hole))
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (t,a,c)) or np.linalg.norm(a)<.9:raise ValueError('PRIVATE_GEOMETRY_INVALID')
    a=a/np.linalg.norm(a); n=np.array([0.,0.,-1.]); cosine=float(a@n)
    if cosine<.5:raise ValueError('PRIVATE_AXIS_UNSAFE')
    depth=float((t-c)@n); inter=t+((c-t)@n)/cosine*a
    entry=float(np.linalg.norm((inter-c)[:2])); tip_r=float(np.linalg.norm((t-c)[:2])); tilt=float(np.arccos(np.clip(cosine,-1,1)))
    sweep=max(entry,tip_r) + R_PEG/cosine if depth>0 else entry+R_PEG/cosine
    return dict(depth_m=depth,entry_radial_m=entry,tip_radial_m=tip_r,tilt_rad=tilt,sweep_radius_m=sweep,clearance_m=R_HOLE-sweep)

def candidate(g,unsafe,speed):
    return bool(not unsafe and TARGET_M<=g['depth_m']<=.030 and g['clearance_m']>=0 and speed<=.03)

# Evaluation Sidecar
from fr3_insert.kinematics import quat_rot

def collect_private_evidence(u, end_id):
    try:
        p=u.robot.data.body_link_pos_w[0,end_id].detach().cpu().numpy().astype(float)
        r=quat_rot(u.robot.data.body_link_quat_w[0,end_id].detach().cpu().numpy().astype(float))
        tip=p+r@np.asarray(u.tip_link_local_m,float)
        axis=r@np.asarray(u.axis_link_local,float)
        hole=np.asarray(u.episode_truth['hole_center_world_m'],float)
        depth=float(hole[2]-tip[2]); radial=float(np.linalg.norm((tip-hole)[:2]))
        tilt=float(np.degrees(np.arccos(np.clip(-axis[2],-1,1))))
        if not np.isfinite([depth,radial,tilt]).all(): raise ValueError('NONFINITE')
        g={'depth_m':depth,'radial_m':radial,'tilt_deg':tilt}
        result={'geometry_private':g,'tip_world_private_m':tip.tolist(),'hole_world_private_m':hole.tolist()}
    except Exception as exc:
        result={'geometry_private':{},'evaluation_error':repr(exc)}
    try: result['contact_physx_sensor']=u.sample_peg_contact_forces()
    except Exception as exc: result['contact_physx_sensor']={};result['contact_evaluation_error']=repr(exc)
    return result

# Initial Acquisition

PROVENANCE = 'CURRENT_RGBD_FRAME_COUNTER_AND_ACTOR_FRESH_MASK'


def visible_masks(obs):
    x = np.asarray(obs, dtype=float)
    if x.ndim != 1 or x.shape[0] not in (42, 54) or not np.isfinite(x).all():
        raise ValueError('ACQUISITION_OBS_INVALID')
    # 与现有 V2.2 reward.step() 的合法可见性判定完全相同。
    coarse = bool(x[32] > .5 and x[40] > .5)
    wrist = bool(np.all(x[33:36] > .5) and x[41] > .5)
    return coarse, wrist


class FirstAcquisitionCredit:
    """回合内状态：从 PPO 第一次动作前的合法观测初始化一次。"""
    def __init__(self):
        self.registered = False
        self.seen_coarse = False
        self.seen_wrist = False

    def register_initial(self, obs42):
        if self.registered:
            raise RuntimeError('ACQUISITION_INITIAL_ALREADY_REGISTERED')
        self.seen_coarse, self.seen_wrist = visible_masks(obs42)
        self.registered = True
        return {'coarse_visible_before_policy': self.seen_coarse,
                'wrist_visible_before_policy': self.seen_wrist}

    def rewards(self, obs54, proof):
        if not self.registered:
            raise RuntimeError('ACQUISITION_INITIAL_NOT_REGISTERED')
        if not isinstance(proof, dict) or proof.get('provenance') != PROVENANCE:
            raise ValueError('ACQUISITION_PROOF_INVALID')
        frames = proof.get('frame_increased')
        if not isinstance(frames, dict) or not isinstance(proof.get('step'), int):
            raise ValueError('ACQUISITION_FRAME_PROOF_INVALID')
        coarse, wrist = visible_masks(obs54)
        source = proof.get('coarse_source')
        camera = ('oblique' if source == 'oblique' else
                  'top' if source == 'top_real_rgbd_fallback' else None)
        # 只给 FrameAttestor 已选定且证明为新帧的来源计分；
        # 腕部优先时不对未经独立证明的粗视觉源额外记奖。
        new_coarse = (coarse and camera is not None and
                      proof.get('mode') == 'coarse:' + camera and
                      bool(proof.get('fresh', False)) and
                      bool(proof.get('raw_oblique_fresh', False)) and
                      bool(frames.get(camera, False)))
        new_wrist = (wrist and proof.get('mode') == 'wrist' and
                     bool(proof.get('fresh', False)) and
                     bool(proof.get('raw_wrist_fresh', False)) and
                     bool(frames.get('wrist', False)))
        bonus_coarse = .12 if new_coarse and not self.seen_coarse else 0.
        bonus_wrist = .18 if new_wrist and not self.seen_wrist else 0.
        if new_coarse:
            self.seen_coarse = True
        if new_wrist:
            self.seen_wrist = True
        return {'first_coarse_acquisition': bonus_coarse,
                'first_wrist_acquisition': bonus_wrist}

# Joint Progress
# -*- coding: utf-8 -*-
from dataclasses import dataclass
import math

# 这些是首次真实 PPO 验证的工程候选，不宣称最优或已收敛。
XY_GAIN_PER_M = 10.0      # XY 改善 0.1mm 给 +0.001
Z_GAIN_PER_M = 7.0        # 安全 Z 改善 0.1mm 给 +0.0007
TILT_GAIN_PER_RAD = 0.4   # 姿态改善 0.001rad 给 +0.0004
Z_OBSERVE_FLOOR_M = .0 # 课程中鼓励从近孔初态下降到孔口，非物理插入奖励；非安全证明
MAX_XY_JUMP_M = .003
MAX_Z_JUMP_M = .003
MAX_TILT_JUMP_RAD = .06
MAX_PROGRESS_REWARD = .006

@dataclass(frozen=True)
class Signal:
    mode: str
    xy_m: float | None
    gap_m: float | None
    tilt_rad: float | None
    fresh: bool

@dataclass(frozen=True)
class Progress:
    xy: float = 0.
    z: float = 0.
    tilt: float = 0.
    reason: str = 'invalid'

class JointProgress:
    def __init__(self): self.reset()
    def reset(self): self.previous=None
    def step(self, signal:Signal, *, done=False):
        vals=(signal.xy_m, signal.gap_m, signal.tilt_rad)
        valid=(signal.fresh and signal.mode in ('coarse:oblique','coarse:top','wrist')
               and all(v is not None and math.isfinite(v) for v in vals)
               and 0 <= vals[0] <= .5 and -.03 <= vals[1] <= .5
               and 0 <= vals[2] <= math.pi)
        if not valid:
            self.reset()
            return Progress(reason='invalid_or_stale')
        # 仅安全观察空间内 Z 越接近观察线越有收益；该处不是插入奖励。
        cur=(signal.mode, float(vals[0]), max(float(vals[1]), Z_OBSERVE_FLOOR_M),float(vals[2]))
        old=self.previous
        self.previous=None if done else cur
        if old is None:return Progress(reason='first_or_reset')
        if old[0]!=cur[0]:return Progress(reason='sensor_switch')
        dxy=old[1]-cur[1]
        dz=old[2]-cur[2]
        dtheta=old[3]-cur[3]
        # 观测突变不能被 PPO 当成大幅接近的奖励。
        if (abs(dxy)>MAX_XY_JUMP_M or abs(dz)>MAX_Z_JUMP_M or
                abs(dtheta)>MAX_TILT_JUMP_RAD):
            return Progress(reason='sensor_jump_rebaseline')
        def clip(v):return float(max(-MAX_PROGRESS_REWARD,min(MAX_PROGRESS_REWARD,v)))
        return Progress(clip(dxy*XY_GAIN_PER_M),clip(dz*Z_GAIN_PER_M),
                        clip(dtheta*TILT_GAIN_PER_RAD),'scored')

# Legal Training Reward
# -*- coding: utf-8 -*-
from fr3_insert.observation import ACTIVE_OBS_DIM as OBS_DIM

FIXED_HOME_Q7=(0.,-0.16696197186014136,0.,-2.17090978948831,0.,2.003939680915107,0.)
import os
HORIZON=4096 if os.environ.get('FR3_COURSE')=='fixed_home' else 1200
PROVENANCE='CURRENT_RGBD_FRAME_COUNTER_AND_ACTOR_FRESH_MASK'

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

def band_score(d,scales):
    return sum(1/(1+(d/s)**2) for s in scales)/len(scales)

class LegalReward:
    requires_sensor_proof=True
    def __init__(self): self.reset()
    def reset(self):
        self.steps=0;self.hold=0;self.last_action=None
        self.first_credit=FirstAcquisitionCredit()
        self.progress=JointProgress();self.last_progress_reason='UNSCORED'
        self.prev_wrist_depth=None;self.preinsert_credit=False
    def mark_initial_observation(self,actor42):
        return self.first_credit.register_initial(actor42)
    def step(self,obs54,*,nominal_tip_B_m,nominal_axis_B,raw_action5,
             motion_status,unsafe=False,sensor_proof=None):
        x=np.asarray(obs54,dtype=float);p=np.asarray(nominal_tip_B_m,dtype=float)
        axis=np.asarray(nominal_axis_B,dtype=float);act=np.asarray(raw_action5,dtype=float)
        if (x.shape!=(OBS_DIM,) or p.shape!=(3,) or axis.shape!=(3,) or act.shape!=(5,)
                or not all(np.isfinite(v).all() for v in (x,p,axis,act))):
            raise ValueError('LEGAL_REWARD_BAD_SHAPE_OR_NONFINITE')
        if (not isinstance(sensor_proof,dict) or sensor_proof.get('provenance')!=PROVENANCE
                or not isinstance(sensor_proof.get('step'),int)):
            raise ValueError('LEGAL_REWARD_SENSOR_PROOF_REQUIRED')
        self.steps+=1
        ob=bool(x[32]>.5 and x[40]>.5)
        wrist=bool(np.all(x[33:36]>.5) and x[41]>.5)
        hole=None;radial=None;tilt=None;depth=None
        if ob:hole=x[14:17]*.1 # 合法 RGB-D 估计在 Base 的孔中心
        if wrist:
            rel=x[17:20]*.04;peg_axis=x[23:26];hole_axis=x[29:32]
            if min(np.linalg.norm(peg_axis),np.linalg.norm(hole_axis))<.9:
                wrist=False
            else:
                hole_axis=hole_axis/np.linalg.norm(hole_axis)
                peg_axis=peg_axis/np.linalg.norm(peg_axis)
                signed=float(rel@hole_axis);depth=-signed
                radial=float(np.linalg.norm(rel-signed*hole_axis))
                tilt=float(np.arccos(np.clip(peg_axis@hole_axis,-1,1)))
        source=sensor_proof.get('mode');camera=sensor_proof.get('camera')
        fresh=(bool(sensor_proof.get('fresh'))
               and isinstance(sensor_proof.get('frame'),int)
               and bool(sensor_proof.get('frame_increased',{}).get(camera,False)))
        mode='blind';errxy=gap=errtilt=None
        if (fresh and source=='wrist' and camera=='wrist' and wrist and
                radial is not None and depth is not None):
            mode='wrist';errxy=radial;gap=-depth;errtilt=tilt
        elif (fresh and source in ('coarse:oblique','coarse:top') and ob and hole is not None
              and camera==source.split(':',1)[1]):
            mode=source
            errxy=float(np.linalg.norm((hole-p)[:2]));gap=float(p[2]-hole[2])
            norm=float(np.linalg.norm(axis))
            if norm>.9:
                # 孔轴方向是固定工作台法向的已知设计，不是随机孔的真值。
                errtilt=float(math.acos(np.clip(abs(axis[2]/norm),0.,1.)))
            else: mode='blind';errxy=gap=errtilt=None
        next_reason='RUNNING'
        speed=float(np.max(np.abs(x[7:14])))
        if (not unsafe and depth is not None and .018<=depth<=.023 and
                radial<=.0008 and tilt<=math.radians(1.5) and speed<=.03):
            self.hold+=1
        else:self.hold=0
        candidate=self.hold>=4
        timeout=self.steps>=HORIZON
        if unsafe: terminal=-2.;next_reason='ENCODER_SAFETY_STOP'
        elif candidate:terminal=3.;next_reason='VISUAL_INSERTION_CANDIDATE'
        elif timeout:terminal=-1.;next_reason='TASK_HORIZON_FAILURE'
        else:terminal=0.
        done=bool(unsafe or candidate or timeout)
        progress=self.progress.step(Signal(mode,errxy,gap,errtilt,mode!='blind'),done=done)
        self.last_progress_reason=progress.reason
        fine=0.
        if radial is not None:
            kdist=radial+.020*math.sin(min(tilt,math.pi/2))
            fine=band_score(kdist,(.006,.002,.0007))
        # Contact-entry credit: only a *fresh Wrist* relative depth increase
        # earns insertion progress. No hovering reward for unchanged depth.
        # This visual scalar is NOT a physical insertion success label.
        insertion_progress=0.
        wrist_fresh=(mode=='wrist')
        if wrist_fresh and depth is not None and radial is not None and tilt is not None:
            d=float(np.clip(depth,0,.021))
            if self.prev_wrist_depth is not None:
                dd=d-self.prev_wrist_depth
                if abs(dd)<=.002:
                    insertion_progress=float(np.clip(18.*dd*max(.0,min(1.,fine)), -.008,.008))
            self.prev_wrist_depth=d
        else:self.prev_wrist_depth=None
        # At most one legal pre-insertion arrival credit per episode.
        preinsert=0.
        if (not self.preinsert_credit and wrist_fresh and depth is not None
                and radial is not None and tilt is not None and
                radial <= .0008 and tilt <= math.radians(1.0) and
                nominal_tip_B_m[2] <= .418 and depth <= 0):
            self.preinsert_credit=True;preinsert=.35
        terms={'step_cost':-.002,'progress_xy':progress.xy,
            'progress_z':progress.z,'progress_tilt':progress.tilt,
            'visual_insertion':insertion_progress,
            'legal_preinsert_arrival_once':preinsert,
            'action_cost':-.0001*float(np.mean(act**2)),
            'action_change':0. if self.last_action is None else
                -.0001*float(np.mean((act-self.last_action)**2)),
            'safety_hold':-.015 if motion_status not in ('JOINT_TARGET_READY','ZERO_MOTION') else 0.,
            'sensor_loss':-.005 if not (ob or wrist) else 0.,
            'terminal':terminal,**self.first_credit.rewards(x,sensor_proof)}
        self.last_action=act.copy()
        return LegalScore(terms,done,bool(candidate and not unsafe),bool(unsafe),
                          next_reason,depth,self.hold,radial,tilt)

# Shallow Training Scalar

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

# Fresh Reward

def smooth(v):
    t=max(0.,min(1.,float(v)));return t*t*(3-2*t)

def risk_weight(depth,clearance):
    return smooth((.003+depth)/.003)*smooth((.0003-clearance)/.0003)

class FreshShaper(TrainingScalarShaper):
    def step(self,depth_m,radial_m,*,unsafe=False,force=None,tilt_rad=0.,clearance_m):
        d,r,t,c=map(float,(depth_m,radial_m,tilt_rad,clearance_m))
        if not all(math.isfinite(x) for x in (d,r,t,c)) or r<0:raise ValueError('INVALID_PRIVATE_GEOMETRY')
        if not isinstance(force,dict) or not force.get('sample_is_valid') or not all(math.isfinite(float(force[k])) for k in ('wall_force_N','bottom_force_N','net_force_N')):raise ValueError('INVALID_CONTACT')
        w=risk_weight(d,c);dz=de=0.
        if self.prev_depth is not None:
            dz=min(d,.020)-min(self.prev_depth,.020)
            de=self.effective_error(self.prev_radial,self.prev_tilt)-self.effective_error(r,t)
        self.prime(d,r,t)
        return ShallowFeedback(120*dz,1000*de,0.,1.-w,False,-240*max(0.,dz)*w)

# Reward Sensor Proof

CAMERAS=('top','oblique','wrist')

class FrameAttestor:
    def __init__(self): self.reset()

    def reset(self):
        self.last={key:None for key in CAMERAS}
        self.last_step=None

    def observe(self, *, step, frames, raw, diagnostic, actor42):
        if not isinstance(step,int) or step<=0 or (self.last_step is not None and step<=self.last_step):
            raise ValueError('REWARD_FRAME_PROOF_NONINCREASING_STEP')
        x=np.asarray(actor42,dtype=float)
        if x.shape!=(42,) or not np.isfinite(x).all():
            raise ValueError('REWARD_FRAME_PROOF_ACTOR42_INVALID')
        advance={};indexes={}
        for name in CAMERAS:
            f=frames[name]
            if not isinstance(f,int) or f<0:
                raise ValueError('REWARD_FRAME_PROOF_INDEX_INVALID:'+name)
            old=self.last[name]
            # 0,1,... can be valid across reset, but a repeated or decreasing
            # counter in one Episode is not a new observation.
            advance[name]=(old is None or f>old)
            self.last[name]=f
            indexes[name]=f
        self.last_step=step
        ob=raw['oblique']; wr=raw['wrist']
        source=str(diagnostic.get('source','none'))
        ob_mask=bool(x[32]>.5 and x[40]>.5)
        wr_mask=bool(x[35]>.5 and x[41]>.5)
        ob_valid=bool(ob.get('valid',False) and ob.get('fresh',False) and ob_mask)
        wr_valid=bool(wr.get('relative_valid',False) and wr.get('fresh',False) and wr_mask)
        if source=='top_real_rgbd_fallback':
            coarse_camera='top'
            # Top fallback must come from the existing validated RGB-D estimator.
            ob_valid &= bool(diagnostic.get('top_valid',False))
        elif source=='oblique':
            coarse_camera='oblique'
        else:
            coarse_camera=None; ob_valid=False
        if wr_valid and advance['wrist']:
            mode='wrist'; camera='wrist'
        elif ob_valid and coarse_camera is not None and advance[coarse_camera]:
            mode='coarse:'+coarse_camera; camera=coarse_camera
        else:
            mode='blind'; camera=None
        return {'step':step,'mode':mode,'camera':camera,
                'fresh':mode!='blind',
                'frame':None if camera is None else indexes[camera],
                'frames':indexes,'frame_increased':advance,
                'raw_oblique_fresh':bool(ob.get('fresh',False)),
                'raw_wrist_fresh':bool(wr.get('fresh',False)),
                'coarse_source':source,
                'actor_coarse_fresh':ob_mask,'actor_wrist_fresh':wr_mask,
                'provenance':'CURRENT_RGBD_FRAME_COUNTER_AND_ACTOR_FRESH_MASK'}
