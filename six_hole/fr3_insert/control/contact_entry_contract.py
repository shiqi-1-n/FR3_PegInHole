# -*- coding: utf-8 -*-
"""FR3 接触入口许可：仅合法 Wrist 估计，和独立物理传感器 MDP 失败终止。

这个模块不能接收真孔位、真实安装变换、真棒尖世界位姿或真值射线。
许可只决定 PPO 原始 5D 动作能否继续执行，不计算替代 PPO 的运动。
"""
from __future__ import annotations
import math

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
