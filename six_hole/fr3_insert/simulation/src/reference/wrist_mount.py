"""FR3 link8 固定腕部相机候选外参（仅依据机器人名义模型）。

特别注意：这个模块绝不接受随机孔位、真实棒安装变换、真实棒尖位置作为输入。
输入 down_link8 是从**机器人标称 USD 刚体姿态**导出的局部名义工具轴。
同一个机器人模型在不同 seed 下，输出外参必须相同；实际摄像头被机器人
遮挡与否仍需以 Isaac Lab 渲染的高空/25mm 图片为准。

所有位置单位 m，旋转为 CameraCfg.OffsetCfg(opengl) 所需的 w/x/y/z。
OpenGL 光轴是相机自身 -Z，图像上方向是相机 +Y。
"""
from __future__ import annotations

import math


def _dot(a, b):
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1],
            a[2]*b[0]-a[0]*b[2],
            a[0]*b[1]-a[1]*b[0])


def _normalize(v):
    a = tuple(float(x) for x in v)
    if len(a) != 3 or not all(math.isfinite(x) for x in a):
        raise ValueError('INVALID_LOCAL_DIRECTION')
    norm = math.sqrt(_dot(a, a))
    if norm < 1e-9:
        raise ValueError('ZERO_LOCAL_DIRECTION')
    return tuple(x/norm for x in a)


def _q_from_axes(x, y, z):
    # 列向量是相机 X/Y/Z 在 link8 坐标中的方向；R 必须正交、右手。
    r00, r01, r02 = x[0], y[0], z[0]
    r10, r11, r12 = x[1], y[1], z[1]
    r20, r21, r22 = x[2], y[2], z[2]
    trace = r00 + r11 + r22
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = (0.25*s, (r21-r12)/s, (r02-r20)/s, (r10-r01)/s)
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        q = ((r21-r12)/s, 0.25*s, (r01+r10)/s, (r02+r20)/s)
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        q = ((r02-r20)/s, (r01+r10)/s, 0.25*s, (r12+r21)/s)
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        q = ((r10-r01)/s, (r02+r20)/s, (r12+r21)/s, 0.25*s)
    norm = math.sqrt(sum(a*a for a in q))
    return tuple(a/norm for a in q)


def opengl_look_at_local(eye_local_m, target_local_m, preferred_up_local):
    """在 link8 局部坐标中计算光轴朝向静态名义目标的相机四元数。"""
    eye = tuple(map(float, eye_local_m))
    target = tuple(map(float, target_local_m))
    forward = _normalize(tuple(target[i]-eye[i] for i in range(3)))
    z_axis = tuple(-v for v in forward)
    up = _normalize(preferred_up_local)
    x_axis = _normalize(_cross(up, z_axis))
    y_axis = _normalize(_cross(z_axis, x_axis))
    return _q_from_axes(x_axis, y_axis, z_axis)


def side_wrist_mount(nominal_down_link8, preset: str) -> dict:
    """生成两组不同侧面的*固定刚性安装*候选。

    nominal_down_link8 来自机器人 USD 初始 link8 的逆旋转与世界 -Z，
    对应无安装误差时的工具名义向下轴；**不能**使用已施加随机扰动的
    PegCollider / ToolMount 位置、tip_world_xyz 或 hole_center_world。

    side_a / side_b 安装于名义工具轴侧面12cm；compact_a 安装于
    side_a 同一侧，但缩短到9cm（仅是视野对照，不代表机械支架已验证）。
    所有方案光轴均指向名义工具轴下方约7.2cm，
    该目标是以 link8 为原点的标称结构尺寸，不是本回合真实孔位。
    首次试验只测试可见性，不宣称这种偏置是可实现的机械支架设计。
    """
    if preset not in ('side_a', 'side_b', 'compact_a', 'compact_up10', 'compact_up20', 'compact_up30', 'compact_up40'):
        raise ValueError('UNKNOWN_WRIST_VIEW_PRESET')
    down = _normalize(nominal_down_link8)
    # 在工具轴的正交平面上构造两个固定对侧安装候选；不利用当前关节或孔信息。
    seed_axis = (1.0, 0.0, 0.0) if abs(down[0]) < 0.9 else (0.0, 1.0, 0.0)
    radial = _normalize(tuple(seed_axis[i]-_dot(seed_axis,down)*down[i] for i in range(3)))
    if preset == 'side_b':
        radial = tuple(-v for v in radial)
    # 仅修改标称相机局部平移/光轴，无关随机 hole/peg 真值。
    # 9cm 为比已拍到棒孔的 12cm side_a 更紧凑的待验证候选，
    # 保持轴向5mm偏移和固定名义瞄准点不变，方便 A/B 归因。
    radial_offset_m = 0.09 if preset in ('compact_a', 'compact_up10', 'compact_up20', 'compact_up30', 'compact_up40') else 0.12
    eye = tuple(radial_offset_m*radial[i] + 0.005*down[i] for i in range(3))
    # 仅改变静态名义瞄准距离：72mm为原始基线，62/52mm为取景候选。
    # 相机平移和名义 down 不变；不可改成读取 hole/peg episode 真值。
    aim_down_m = {'compact_up10': 0.062, 'compact_up20': 0.052, 'compact_up30': 0.042, 'compact_up40': 0.032}.get(preset, 0.072)
    target = tuple(aim_down_m*down[i] for i in range(3))
    up = tuple(-v for v in down)
    rot = opengl_look_at_local(eye, target, up)
    return {
        'preset': preset,
        'radial_offset_m': radial_offset_m,
        'local_pos_m': eye,
        'local_rot_wxyz': rot,
        'nominal_aim_point_local_m': target,
        'nominal_tool_down_link8': down,
        'source': 'static_robot_usd_nominal_geometry_no_episode_truth',
    }
