# -*- coding: utf-8 -*-
"""XY/Z/姿态联合进展：只使用合法的新鲜视觉与名义 FK。

位置单位 m、角度单位 rad。奖励只对同一来源的连续观测差值计分。
注意：这里刻意不使用 PhysX 真孔位、真实安装扰动和诊断几何。
"""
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
