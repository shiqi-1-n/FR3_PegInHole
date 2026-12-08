"""FR3 插孔仿真：与 Isaac Lab / USD 无关的几何和随机化工具。

将此文件独立出来的原因：
1. 可以在本地普通 Python 测试圆孔内径、扇区顶点和随机范围；不必启动 GPU 仿真。
2. 这是环境**特权真值**的生成代码，不代表允许传给 policy 神经网络。
3. 所有长度使用国际单位制 m；名字里包含 mm 的量是明确换算后才输出。
"""
from __future__ import annotations
import math
import numpy as np

PEG_DIAMETER_M = 0.020    # 老师指定的圆柱直径：20 mm
HOLE_DIAMETER_M = 0.023   # 老师指定的孔内径：23 mm
PEG_LENGTH_M = 0.040      # 本项目当前工程假设：40 mm
HOLE_DEPTH_M = 0.030      # 本项目当前工程假设：30 mm
SUCCESS_DEPTH_M = 0.020  # 20 mm 是待验证的验收候选，不代表已通过物理验收
HOLE_BASE_WORLD = (0.50, 0.00, 0.40)  # m：hole 基准孔口坐标
HOLE_RANDOM_HALF_RANGE_M = 0.050      # x/y 各 ±5 cm，覆盖 10cm×10cm
MOUNT_RANDOM_HALF_RANGE_M = 0.005     # link8 局部 x/y 各 ±5 mm
MOUNT_ROTATION_HALF_RANGE_DEG = 1.0    # 工程候选：局部 x/y 各 ±1°；老师尚未指定角度范围
HOLE_OUTER_RADIUS_M = 0.035
WALL_SEGMENTS = 128  # 连续环形孔壁的圆周细分数：改变的是几何精度，不是128个独立碰撞体
CONTACT_OFFSET_M = 0.0004
REST_OFFSET_M = 0.0


def sample_episode(seed: int) -> dict:
    """每次仿真进程开始时抽样一次。平移和旋转都固定在这一回合。"""
    rng = np.random.default_rng(int(seed))
    dh = rng.uniform(-HOLE_RANDOM_HALF_RANGE_M, HOLE_RANDOM_HALF_RANGE_M, 2)
    dm = rng.uniform(-MOUNT_RANDOM_HALF_RANGE_M, MOUNT_RANDOM_HALF_RANGE_M, 2)
    dr = rng.uniform(-MOUNT_ROTATION_HALF_RANGE_DEG, MOUNT_ROTATION_HALF_RANGE_DEG, 2)
    return {
        "seed": int(seed),
        "hole_center_world_m": [float(HOLE_BASE_WORLD[0] + dh[0]),
                                 float(HOLE_BASE_WORLD[1] + dh[1]), float(HOLE_BASE_WORLD[2])],
        "hole_xy_offset_m": [float(v) for v in dh],
        "mount_xy_in_link8_m": [float(v) for v in dm],
        "mount_roll_pitch_deg": [float(v) for v in dr],  # [绕安装局部 X, 绕安装局部 Y]，只给场景生成和离线报告
    }


def smooth_annular_wall_mesh() -> dict:
    """生成单个连续的空心圆柱孔壁 USD Mesh 所需的几何数据（不依赖 Isaac Sim）。

    四个连续表面：孔口上环面、外圆柱面、内圆柱面、底部环面。
    这里的“连续”指由**同一个**网格连接各个面，而不是 N 个独立的碰撞体。

    - 孔口位于局部 z=0，孔底位于 z=-HOLE_DEPTH_M。
    - 中心的通道完全空心；底部支撑板由场景代码另行放置于 z=-深度 以下。
    - 内壁采用内切边距恰好为 11.5 mm 的高精度正 N 边形，避免把孔径缩小。
    - face-varying 法线对圆柱侧壁做平滑渲染、对上下面保留清晰边缘。
    - 这仅定义网格；静态 Triangle Mesh 碰撞设置在 scene_preview.py 中。

    输出的 triangle_indices 是连续三角形索引；normals 是逐三角顶点法线。
    """
    n = WALL_SEGMENTS
    r_in = (HOLE_DIAMETER_M / 2.0) / math.cos(math.pi / n)
    r_out = HOLE_OUTER_RADIUS_M
    h = HOLE_DEPTH_M
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        pts.extend([
            (r_in*c, r_in*s, 0.0),     # 4k + 0：内圆周顶端
            (r_out*c, r_out*s, 0.0),    # 4k + 1：外圆周顶端
            (r_in*c, r_in*s, -h),       # 4k + 2：内圆周底端
            (r_out*c, r_out*s, -h),     # 4k + 3：外圆周底端
        ])

    triangles = []
    face_normals = []
    surface_counts = {'top': 0, 'outer': 0, 'inner': 0, 'bottom': 0}

    def add_tri(a: int, b: int, c: int, surface: str):
        """面顶点顺序采用右手规则；法线只影响显示，不影响碰撞几何。"""
        triangles.append((a, b, c))
        surface_counts[surface] += 1
        for idx in (a, b, c):
            if surface == 'top':
                face_normals.append((0.0, 0.0, 1.0))
            elif surface == 'bottom':
                face_normals.append((0.0, 0.0, -1.0))
            else:
                x, y, _ = pts[idx]
                r = math.hypot(x, y)
                sign = -1.0 if surface == 'inner' else 1.0
                face_normals.append((sign*x/r, sign*y/r, 0.0))

    for i in range(n):
        j = (i+1) % n
        it0, ot0, ib0, ob0 = (4*i, 4*i+1, 4*i+2, 4*i+3)
        it1, ot1, ib1, ob1 = (4*j, 4*j+1, 4*j+2, 4*j+3)
        # 上环面 +Z
        add_tri(it0, ot0, ot1, 'top')
        add_tri(it0, ot1, it1, 'top')
        # 外侧壁：法线向外
        add_tri(ot0, ob0, ob1, 'outer')
        add_tri(ot0, ob1, ot1, 'outer')
        # 内侧壁：法线朝向孔的中心（负径向）
        add_tri(it0, it1, ib1, 'inner')
        add_tri(it0, ib1, ib0, 'inner')
        # 底环面 -Z；圆孔中心始终不加盖板
        add_tri(ib0, ib1, ob1, 'bottom')
        add_tri(ib0, ob1, ob0, 'bottom')

    return {
        'points': pts,
        'triangles': triangles,
        'face_vertex_normals': face_normals,
        'surface_counts': surface_counts,
        'inner_flat_radius_m': HOLE_DIAMETER_M / 2.0,
    }


def validate_dimensions() -> None:
    """在任何 USD 创建前调用，避免错误几何进入物理场景。"""
    if not (0 < PEG_DIAMETER_M < HOLE_DIAMETER_M):
        raise ValueError("棒直径必须小于孔直径")
    if not (0 < SUCCESS_DEPTH_M < HOLE_DEPTH_M < PEG_LENGTH_M):
        raise ValueError("棒长、孔深及成功深度不自洽")
    if not (0 <= MOUNT_ROTATION_HALF_RANGE_DEG <= 3):
        raise ValueError("安装旋转候选范围超过已设计的 0..3° 保护区间")
    if WALL_SEGMENTS < 16 or HOLE_OUTER_RADIUS_M <= HOLE_DIAMETER_M / 2:
        raise ValueError("孔壁圆周细分数或外径设置错误")
    if REST_OFFSET_M >= CONTACT_OFFSET_M:
        raise ValueError("接触偏移必须大于 rest offset")
