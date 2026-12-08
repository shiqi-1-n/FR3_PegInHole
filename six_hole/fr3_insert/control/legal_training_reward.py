# -*- coding: utf-8 -*-
"""统一纯 PPO 54D 合法感知奖励：非接触 XY/Z/姿态联合进展。

无真实孔位、真实棒安装变换、PhysX 接触标签、特权 IK；只向 PPO
返回标量。真实插入深度仅使用合法 Wrist 相对视觉估计，不能用名义
FK 假装插入。终止保持 V2.2 的训练候选规则，不表示已认证物理成功。
"""
from dataclasses import dataclass
import math
import numpy as np
from active_visual_features import OBS_DIM
from joint_progress import JointProgress,Signal
from initial_acquisition import FirstAcquisitionCredit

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
