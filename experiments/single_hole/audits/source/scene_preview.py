"""FR3 Peg-in-Hole 新工程：场景可视化与关节运动冒烟测试。

【本程序包含的工程能力】
1) Isaac Lab DirectRLEnv 加载 **Franka FR3**（不是 Panda）。
2) 在仿真启动前，给 /Robot/fr3_link8 添加带 CollisionAPI 的 20 mm 圆柱棒。
   棒只是 fr3_link8 的子碰撞形状，**不能**另加 RigidBodyAPI 导致断开挂载。
3) 在 /World/envs/env_0/Hole 下创建一个连续高精度空心环形网格、孔底板和支承。
4) 孔位 XY 各 ±5 cm；安装平移 XY 各 ±5 mm；安装旋转 X/Y 各 ±1°（候选范围）。
5) joint-smoke 模式下用本体关节积分控制轻微移动 J1，以检查 link8 与棒尖跟随。
6) 导出 USD，保存特权审计报告；留给学生的观测接口仅为 14 维关节状态。

【严格不宣称】
- 本程序没有训练网络、没有执行插孔、没有完成 IK 或接触负对照。
- 验收的是“USD 碰撞配置 + Isaac Lab 运动链路”，不是“物理碰撞响应已经验证”。
- 不是多回合随机训练环境；随机化只在每个新仿真进程创建场景前执行一次。
- 关节速度读数的物理准确性仍须在新环境实测复核。

【重要位置与单位】
长度 m（报告同时换算 mm），角度 rad，时间 s。
20mm 棒、23mm 孔为老师指定；40mm 长、30mm 深是当前工程设定；20mm 插入门槛尚待验证。
link8 局部坐标暂时充当 flange 的工程代理，真实法兰/TCP 标定仍须单独核对。
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

# Isaac Lab 要求 AppLauncher 在导入 omni / pxr 等 Kit/PhysX 依赖之前运行。
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='FR3 单孔场景预览 / 关节冒烟测试')
parser.add_argument('--seed', type=int, default=20261027)
parser.add_argument('--output', type=Path, default=Path('runs/scene_preview.json'))
parser.add_argument('--steps', type=int, default=120, help='joint-smoke 模式的控制步数，建议 120')
parser.add_argument('--preinsert-guidance', choices=('direct', 'bounded', 'profiled'), default='direct',
                    help='仅ik-preinsert：direct/ bounded/ profiled，其中 profiled 可独立验收120/60/25mm')
parser.add_argument('--high-xy-profile', type=int, choices=(0, 1), default=0,
                    help='仅预插入或接触诊断：1=高空XY采用有状态的限速轨迹；默认0保留原方案')
parser.add_argument('--entry-stop-depth-mm', type=int, choices=(2, 20), default=2,
                    help='仅ik-contact-probe工程诊断：2mm原始探针；20mm直接连续下插，均不属于正式策略')
parser.add_argument('--wall-positive-control', type=int, choices=(0, 1), default=0,
                    help='只用于 ik-contact-probe：2mm 静止几何入口后，以低速向孔壁横移进行独立接触正向对照')
parser.add_argument('--preinsert-stop-clearance-mm', type=int, choices=(120, 60, 25), default=120,
                    help='仅用于 profiled 工程诊断：120/60/25mm 各自严格静止保持后停止；25mm仍不接触孔')
parser.add_argument('--wrist-view-preset', choices=('legacy', 'side_a', 'side_b', 'compact_a', 'compact_up10', 'compact_up20', 'compact_up30', 'compact_up40'), default='legacy',
                    help='仅RGBD诊断：固定腕部外参候选；legacy保留旧图像作为对照，side_a/side_b为12cm两侧安装，compact_a为同侧9cm候选')
# 仅用于非策略控制的可观测性对照实验：创建场景时覆盖棒安装平移，其他随机量保持不变。
# 不允许该参数进入正式插孔控制，也不把覆盖值传给任何图像检测器。
parser.add_argument('--mount-obs-offset-mm', type=float, nargs=2, metavar=('DX_MM','DY_MM'), default=None,
                    help='仅rgbd-smoke+参考关节姿态回放：覆盖棒相对link8的XY安装平移，单位mm')
parser.add_argument('--mount-obs-q-file', type=Path, default=None,
                    help='仅rgbd-smoke：读取先前25mm静止点的7维关节姿态作为相同姿态对照')
parser.add_argument('--rgbd-nearhole', type=int, choices=(0, 1), default=0,
                    help='仅ik-preinsert+profiled+25mm：在oracle轨迹的high_xy/25mm保存视觉截图，不训练策略')
parser.add_argument('--mode', choices=('preview', 'joint-smoke', 'ik-smoke', 'ik-xy', 'ik-preinsert', 'ik-contact-probe', 'gravity-hold', 'rgbd-smoke'), default='preview',
                    help='preview：GUI预览；joint-smoke：关节冒烟；rgbd-smoke：两台世界固定+一台link8腕部相机观测验证')
# 仅用于研究关节执行偏差，不改变正式控制器默认行为。
parser.add_argument('--ik-xy-integral', choices=('baseline', 'zero_after_warmup'), default='baseline',
                    help='高空XY对准积分偏置消融：baseline完全保持原行为；zero_after_warmup在预热结束后清零并禁止积分')
# 工程诊断专用：静态保持及高空 XY 对准可比较重力前馈 ON/OFF。
# 与正式学生策略完全隔离；绝不借此读取孔位或随机安装真值。
parser.add_argument('--gravity-ff', choices=('off','on'), default='off',
                    help='仅 gravity-hold / ik-xy 工程诊断可用，off=零前馈，on=PhysX重力广义力前馈')
# FR3_ABSOLUTE_TRUTH_AUDIT_V1: 显式 opt-in，仅工程审计可写特权真值侧文件。
parser.add_argument('--diagnostic-truth-sidecar', action='store_true',
                    help='仅 rgbd-smoke + mount-obs-q-file：在独立私有目录保存与 RGB-D 同时刻的真实棒孔几何')
# FR3_OFFAXIS_RGBD_HOLDOUT_V1: 受控非零横向偏差，只允许独立 RGB-D 工程诊断。
parser.add_argument('--offaxis-eval-offset-mm', nargs=2, type=float, default=None,
                    metavar=('DX_MM', 'DY_MM'),
                    help='仅诊断：oracle预插入各阶段XY目标相对真实孔中心的偏移(mm)，不改变采集/估计器输入')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# FR3_OFFAXIS_RGBD_HOLDOUT_V1: 拒绝把特权偏差注入普通控制入口。
if args.offaxis_eval_offset_mm is not None:
    dx_mm, dy_mm = (float(v) for v in args.offaxis_eval_offset_mm)
    if (not math.isfinite(dx_mm) or not math.isfinite(dy_mm)
            or not 1.0 <= math.hypot(dx_mm, dy_mm) <= 3.5):
        parser.error('offaxis偏差长度必须在1.0..3.5mm内，且两个分量有限')
    if not (args.mode == 'ik-preinsert'
            and args.preinsert_guidance == 'profiled'
            and args.preinsert_stop_clearance_mm == 25
            and args.high_xy_profile == 1
            and args.rgbd_nearhole == 1
            and args.diagnostic_truth_sidecar
            and args.wrist_view_preset == 'compact_up30'):
        parser.error('offaxis仅允许 profiled 25mm oracle + RGBD + 私有侧文件诊断，不允许策略或接触模式')
# FR3_ABSOLUTE_TRUTH_AUDIT_V1: 绝不允许普通 scene/策略入口导出此侧文件。
if args.diagnostic_truth_sidecar:
    static_mount_ab = (
        args.mode == 'rgbd-smoke'
        and args.mount_obs_q_file is not None
        and args.mount_obs_offset_mm is not None
    )
    oracle_nearhole_capture = (
        args.mode == 'ik-preinsert'
        and bool(args.rgbd_nearhole)
        and args.preinsert_guidance == 'profiled'
        and args.preinsert_stop_clearance_mm == 25
    )
    if not (static_mount_ab or oracle_nearhole_capture):
        parser.error(
            '--diagnostic-truth-sidecar 仅允许 rgbd-smoke 静态安装A/B，'
            '或 ik-preinsert + profiled + 25mm 的隔离视觉诊断'
        )
if (args.mount_obs_offset_mm is None) != (args.mount_obs_q_file is None):
    parser.error('mount-obs-offset-mm 和 mount-obs-q-file 必须同时指定')
if args.mount_obs_q_file is not None:
    if args.mode != 'rgbd-smoke' or args.rgbd_nearhole:
        parser.error('安装偏差对照只能使用独立 rgbd-smoke 模式；禁止注入插入控制')
    if any(not math.isfinite(float(v)) or abs(float(v)) > 5.000001
           for v in args.mount_obs_offset_mm):
        parser.error('安装偏差必须在 +/-5 mm 内')
if args.high_xy_profile and args.mode not in ('ik-preinsert', 'ik-contact-probe'):
    parser.error('--high-xy-profile 仅允许预插入/接触工程诊断')
if args.entry_stop_depth_mm != 2 and args.mode != 'ik-contact-probe':
    parser.error('--entry-stop-depth-mm 只允许在ik-contact-probe使用')
if args.wall_positive_control and args.entry_stop_depth_mm != 2:
    parser.error('主动触壁仅允许2mm探针，不得与20mm插入混用')
if args.wall_positive_control and args.mode != 'ik-contact-probe':
    parser.error('--wall-positive-control 仅用于 ik-contact-probe 的实验性接触正向对照')
if args.ik_xy_integral != 'baseline' and args.mode != 'ik-xy':
    parser.error('--ik-xy-integral 仅可用于 ik-xy 工程诊断')
if args.mode in ('ik-smoke', 'ik-xy') and not (150 <= args.steps <= 580):
    parser.error('ik-smoke/ik-xy: --steps 必须在 150..580 范围内')
if args.mode in ('ik-preinsert', 'ik-contact-probe'):
    max_steps = ({120: 650, 60: 1200, 25: 1500})[args.preinsert_stop_clearance_mm]
    if args.mode == 'ik-contact-probe':
        max_steps = 1600
    if not (300 <= args.steps <= max_steps):
        parser.error(f'ik-preinsert/contact-probe: --steps 必须在 300..{max_steps} 范围内')
if args.mode == 'ik-contact-probe' and (args.preinsert_guidance != 'profiled' or args.preinsert_stop_clearance_mm != 25):
    parser.error('首次接触诊断必须使用 profiled 并完整通过 25mm 阶段')
if args.preinsert_stop_clearance_mm != 120 and not (args.mode in ('ik-preinsert', 'ik-contact-probe') and args.preinsert_guidance == 'profiled'):
    parser.error('60/25mm 终点只在 ik-preinsert + profiled 模式使用')
if args.mode not in ('ik-preinsert', 'ik-contact-probe') and args.preinsert_guidance != 'direct':
    parser.error('--preinsert-guidance 仅在 ik-preinsert 中允许')
if args.mode in ('ik-preinsert', 'ik-contact-probe') and args.gravity_ff != 'on':
    parser.error('ik-preinsert 工程诊断必须启用 --gravity-ff on；不得默默退回无补偿控制')
if args.wrist_view_preset != 'legacy' and not (args.mode == 'rgbd-smoke' or args.rgbd_nearhole):
    parser.error('wrist-view-preset仅用于RGBD观察诊断，不能带入20mm插入控制')
if args.rgbd_nearhole and not (args.mode == 'ik-preinsert'
                                 and args.preinsert_guidance == 'profiled'
                                 and args.preinsert_stop_clearance_mm == 25
                                 and args.high_xy_profile == 1):
    parser.error('rgbd-nearhole 只允许 ik-preinsert + profiled + high-xy-profile=1 + 25mm')
if args.mode == 'rgbd-smoke' and not (8 <= args.steps <= 40):
    parser.error('rgbd-smoke: --steps 请设置为 8..40（仅短时观测检查）')
if args.mode == 'joint-smoke' and not (105 <= args.steps <= 300):
    parser.error('joint-smoke 模式 --steps 请设置为 105..300')
if args.mode == 'preview' and args.headless:
    parser.error('preview 模式需要图形窗口；无显示环境请改用 --mode joint-smoke --headless 导出 USD')
if (args.mode not in ('gravity-hold', 'ik-xy', 'ik-preinsert', 'ik-contact-probe')
        and not (args.mode == 'rgbd-smoke' and args.mount_obs_q_file is not None)) and args.gravity_ff != 'off':
    parser.error('--gravity-ff on 只支持 gravity-hold / ik-xy / ik-preinsert 工程诊断')
if args.mode == 'gravity-hold' and not (50 <= args.steps <= 200):
    parser.error('gravity-hold: --steps 必须在50..200内')
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# 以下导入均需要 Kit 已启动。
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import omni.usd  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402
from fr3_sim import geometry as geom  # noqa: E402
from fr3_sim.perception.rgbd_health import inspect_rgbd_frame, save_rgbd_frame  # noqa: E402
from fr3_sim.perception.wrist_mount import side_wrist_mount  # noqa: E402
from fr3_sim.control.gravity_ff import extract_joint_gravity_forces, clipped_gravity_effort  # noqa: E402

VERSION = 'FR3_SCENE_BASELINE'
FR3_RELATIVE_USD = '/Isaac/Robots/FrankaRobotics/FrankaFR3/fr3.usd'
ASSET_ROOT = get_assets_root_path()
if not ASSET_ROOT:
    raise RuntimeError('找不到官方 Isaac Sim Assets Root；不自动换成 Panda')
FR3_USD = ASSET_ROOT + FR3_RELATIVE_USD
ARM_NAMES = [f'fr3_joint{i}' for i in range(1, 8)]
ENV_ROOT = '/World/envs/env_0'
ROBOT_ROOT = ENV_ROOT + '/Robot'
LINK8_PATH = ROBOT_ROOT + '/fr3_link8'
MOUNT_PATH = LINK8_PATH + '/ToolMount'
PEG_PATH = MOUNT_PATH + '/PegCollider'
HOLE_PATH = ENV_ROOT + '/Hole'
WALL_PATH = HOLE_PATH + '/Wall'  # 单个 Mesh：不再创建 segment_00...segment_31

# 固定在世界工作空间的相机安装参数，不能以随机孔位或工具安装真值确定位置。
# 顶部相机不能正对竖直向下（视线与世界up轴平行，会使look-at姿态退化）；
# 因此设置固定的Y方向偏置。这只是观测链路初案；像素精度和遮挡尚未验收。
RGBD_RIG = {
    'top': ((0.50, -0.08, 0.90), (0.50, 0.00, 0.40)),
    'oblique': ((0.82, -0.30, 0.73), (0.50, 0.00, 0.40)),
}
# 腕部相机：相对于 fr3_link8 固定。禁止从随机安装的 ToolMount/PegCollider 获取任何位置。
# 这里的局部偏置和倾角仅为可视性试验初值：偏置在 link8 一侧，朝局部工具轴略微内倾。
# 注意：未通过实际相机截图确认视野，绝不把该姿态标记为已验收安装方案。
WRIST_CAMERA_LOCAL_POS_M = (0.055, -0.050, 0.040)
# OpenGL 光学相机前方为本地 -Z；以下姿态固定，不依赖当回合孔位/棒安装真值。
WRIST_CAMERA_LOCAL_ROT_WXYZ = (0.8917, 0.2830, 0.3200, 0.1494)
RGBD_CAMERA_NAMES = ('top', 'oblique', 'wrist')
RGBD_HEIGHT, RGBD_WIDTH = 240, 320
SIM_DT = 1.0 / 240.0
DECIMATION = 12
CTRL_DT = SIM_DT * DECIMATION
KP, KD, KI = 400.0, 40.0, 1.0
MAX_BIAS_RAD = 0.12
MAX_BIAS_CHANGE_PER_STEP_RAD = 0.004
HOLD_STEPS = 80
RAMP_STEPS = 20
J1_TARGET_SHIFT_RAD = 0.0135

# 沿用历史仿真中的简化法兰约定：关闭原厂夹爪的碰撞和视觉：
# link8 和 PegCollider 必须保持碰撞。子树本身仍含原厂质量/惯量，后续单独处理。
UNUSED_GRIPPER_PARTS = ('fr3_hand', 'fr3_leftfinger', 'fr3_rightfinger', 'fr3_hand_tcp')


def as_finite_list(value):
    """序列化之前确保没有 NumPy 标量或 CUDA Tensor，避免之前 np.bool_ 的错误。"""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise RuntimeError(f'JSON指标存在 NaN/Inf：{arr}')
    return arr.tolist()


def apply_collision(prim):
    """PhysX 碰撞体开关。接触 offset 仅为检测距离，不是允许穿透的距离。"""
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(geom.CONTACT_OFFSET_M)
    api.CreateRestOffsetAttr(geom.REST_OFFSET_M)


def make_box(stage, path, center, size_xyz, color):
    """静态长方体；size_xyz 是 x/y/z 的**总长度**，不是半长。"""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
    cube.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size_xyz]))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    apply_collision(cube.GetPrim())


def create_hole_in_env(stage, episode):
    """创建具有光滑视觉内壁的**单个静态环形碰撞网格**。

    为什么采用 Triangle Mesh，而不是一个 convexHull？
    - 空心圆环是非凸几何，单个凸包会把中间孔洞填满。
    - 孔座在世界中固定，**没有 RigidBodyAPI**；对静态场景几何，
      PhysX 可以使用原始 Triangle Mesh 碰撞，不必做 32 段凸分解。
    - 128 个圆周顶点只是网格精度，整个孔壁始终是一个 Mesh 物体。
    - 视觉法线做圆柱面平滑，但碰撞仍是多边形的近似，后续必须实测物理接触。

    位置随机化保留原样：整块孔座由 Hole 父节点整体移动。
    """
    if stage.GetPrimAtPath(HOLE_PATH).IsValid():
        raise RuntimeError('已经存在 Hole，不得重复覆盖旧孔座')
    hole = UsdGeom.Xform.Define(stage, HOLE_PATH)
    hole.AddTranslateOp().Set(Gf.Vec3d(*episode['hole_center_world_m']))

    data = geom.smooth_annular_wall_mesh()
    mesh = UsdGeom.Mesh.Define(stage, WALL_PATH)
    pts = data['points']
    tris = data['triangles']
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr([v for tri in tris for v in tri])
    xyz = list(zip(*pts))
    mesh.CreateExtentAttr([Gf.Vec3f(*(min(c) for c in xyz)),
                           Gf.Vec3f(*(max(c) for c in xyz))])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.55, 0.85)])
    # 仅渲染使用的插值法线。顶/底环面保持平整，内/外圆柱面呈平滑曲面。
    mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in data['face_vertex_normals']])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    apply_collision(mesh.GetPrim())
    if mesh.GetPrim().HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('孔壁误设为动态刚体，静态三角网格碰撞不可用')
    # USD 约定：approximation='none' 表示使用原始三角网格进行静态碰撞。
    # 必须在 Isaac Lab / PhysX 中做实际穿透、接触力和低速插入验证。
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')

    plate = 0.020  # m，孔底板厚度 20 mm，顶部位于孔口下方 30 mm 处
    make_box(stage, HOLE_PATH + '/BottomPlate',
             (0, 0, -geom.HOLE_DEPTH_M - plate / 2), (0.14, 0.14, plate), (0.46, 0.46, 0.46))
    # 支撑台从地面延伸至孔底板，不会封住孔口或孔内 0..30mm 的通道。
    pedestal_h = geom.HOLE_BASE_WORLD[2] - geom.HOLE_DEPTH_M - plate
    if pedestal_h > 0:
        make_box(stage, HOLE_PATH + '/Pedestal',
                 (0, 0, -geom.HOLE_DEPTH_M - plate - pedestal_h / 2),
                 (0.14, 0.14, pedestal_h), (0.3, 0.32, 0.34))


def make_peg_on_link8(stage, episode):
    """在机器人的 link8 下挂圆柱子碰撞体，而非创建可掉落的独立棒刚体。

    USD 的 link8 预仿真姿态用于定义一个**工具局部安装坐标约定**：局部 -Z
    映射为当前 USD 世界 -Z。Lab reset 的关节姿态可能与该 USD 预设不同，
    因此 reset 后必须报告运行时棒轴的倾角，不能默认它已经竖直。
    """
    link = stage.GetPrimAtPath(LINK8_PATH)
    if not link.IsValid() or not link.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f'FR3 link8 尚未完整生成：{LINK8_PATH}')
    if link.IsInstance() or link.IsInstanceProxy():
        raise RuntimeError('FR3 link8 是USD实例，不允许直接在其下追加Collider')
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    link_mat = xcache.GetLocalToWorldTransform(link)
    inv = link_mat.GetInverse()
    down_local = inv.TransformDir(Gf.Vec3d(0, 0, -1))
    n = math.sqrt(sum(float(v)**2 for v in down_local))
    if not math.isfinite(n) or n < 1e-8:
        raise RuntimeError('无法确定 link8 的 USD 初始安装方向')
    down_local = Gf.Vec3d(*(float(v)/n for v in down_local))
    q = Gf.Rotation(Gf.Vec3d(0, 0, -1), down_local).GetQuat()
    mount = UsdGeom.Xform.Define(stage, MOUNT_PATH)
    mount.AddTranslateOp().Set(Gf.Vec3d(*episode['mount_xy_in_link8_m'], 0.0))
    # 安装姿态 = 名义棒轴朝下旋转 × 每回合局部 X/Y 小角度扰动。
    # 必须修改实际 USD xform，不能只修改可视化或者日志。
    rx_deg, ry_deg = episode['mount_roll_pitch_deg']
    base_rot = Gf.Rotation(q)
    delta_rot = (Gf.Rotation(Gf.Vec3d(1., 0., 0.), float(rx_deg))
                 * Gf.Rotation(Gf.Vec3d(0., 1., 0.), float(ry_deg)))
    mounted_q = (base_rot * delta_rot).GetQuat()
    mount.AddOrientOp().Set(Gf.Quatf(float(mounted_q.GetReal()),
                                      Gf.Vec3f(*mounted_q.GetImaginary())))
    rod = UsdGeom.Cylinder.Define(stage, PEG_PATH)
    rod.CreateRadiusAttr(geom.PEG_DIAMETER_M / 2)
    rod.CreateHeightAttr(geom.PEG_LENGTH_M)
    rod.CreateAxisAttr('Z')
    rod.AddTranslateOp().Set(Gf.Vec3d(0., 0., -geom.PEG_LENGTH_M / 2))
    rod.CreateDisplayColorAttr([Gf.Vec3f(0.98, 0.58, 0.06)])
    apply_collision(rod.GetPrim())
    if rod.GetPrim().HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('棒被错误设成了独立刚体，无法随 link8 正确运动')
    # 几何是在 PhysX 开始前定义的：从 USD 坐标链计算固定的 link8 局部棒尖/头端。
    xcache.Clear()
    rod_to_world = xcache.GetLocalToWorldTransform(rod.GetPrim())
    tip_world = rod_to_world.Transform(Gf.Vec3d(0, 0, -geom.PEG_LENGTH_M / 2))
    head_world = rod_to_world.Transform(Gf.Vec3d(0, 0, geom.PEG_LENGTH_M / 2))
    tip_local_point = inv.Transform(tip_world)
    head_local_point = inv.Transform(head_world)
    tip_local = np.array([float(tip_local_point[i]) for i in range(3)], dtype=float)
    head_local = np.array([float(head_local_point[i]) for i in range(3)], dtype=float)
    v = tip_local - head_local
    length = float(np.linalg.norm(v))
    if abs(length - geom.PEG_LENGTH_M) > 1e-5:
        raise RuntimeError(f'棒在link8局部坐标的长度错误：{length}m')
    return tip_local, v / length


def deactivate_factory_gripper_colliders(stage):
    """沿用已有的简化任务约定：关闭原厂夹爪接触，不影响棒和孔。

    注意：并没有改造官方 FR3 的真实 flange、惯量和传感器模型。
    """
    off = []
    for body_name in UNUSED_GRIPPER_PARTS:
        root = stage.GetPrimAtPath(f'{ROBOT_ROOT}/{body_name}')
        if not root.IsValid():
            raise RuntimeError(f'缺失原厂夹爪刚体：{body_name}')
        UsdGeom.Imageable(root).MakeInvisible()
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
                if not attr:
                    attr = UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr()
                attr.Set(False)
                off.append(str(prim.GetPath()))
    for name in ('fr3_leftfinger', 'fr3_rightfinger'):
        if not any('/'+name+'/' in p for p in off):
            raise RuntimeError(f'没有定位到 {name} 的碰撞，禁止盲目继续')
    return off


def inspect_collision_stage(stage, episode, disabled):
    """静态检查：孔为单个 Triangle Mesh；棒碰撞与原来的安装关系不变。"""
    wall_prim = stage.GetPrimAtPath(WALL_PATH)
    if not wall_prim.IsValid() or not wall_prim.IsA(UsdGeom.Mesh):
        raise RuntimeError(f'缺少连续孔壁 Mesh：{WALL_PATH}')
    if not wall_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError('连续孔壁没有碰撞体')
    if wall_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('孔壁被设置为动态刚体，不能使用静态三角网格碰撞')
    coll = UsdPhysics.MeshCollisionAPI(wall_prim)
    if not coll or str(coll.GetApproximationAttr().Get()) != 'none':
        raise RuntimeError('孔壁必须设置 Triangle Mesh approximation=none')
    triangles = UsdGeom.Mesh(wall_prim).GetFaceVertexCountsAttr().Get()
    expected_triangles = 8 * geom.WALL_SEGMENTS
    if len(triangles) != expected_triangles or any(int(v) != 3 for v in triangles):
        raise RuntimeError(f'孔壁面数错误：{len(triangles)}，预期 {expected_triangles}')
    peg = stage.GetPrimAtPath(PEG_PATH)
    if not peg.IsValid() or not peg.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError('缺失棒碰撞')
    if peg.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('棒错误地成为独立刚体')
    checked = [WALL_PATH, PEG_PATH, HOLE_PATH+'/BottomPlate', HOLE_PATH+'/Pedestal']
    for path in checked:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError(f'缺失关键碰撞体：{path}')
        enabled_attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
        if enabled_attr and enabled_attr.Get() is False:
            raise RuntimeError(f'关键碰撞体已关闭：{path}')
    if PEG_PATH in disabled or WALL_PATH in disabled:
        raise RuntimeError('错误关闭棒或孔壁碰撞')
    hole_origin = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
        stage.GetPrimAtPath(HOLE_PATH)).Transform(Gf.Vec3d(0, 0, 0))
    measured = np.asarray(hole_origin, dtype=float)
    target = np.asarray(episode['hole_center_world_m'], dtype=float)
    if not np.allclose(measured, target, atol=1e-7):
        raise RuntimeError(f'孔随机位置错误：{measured} vs {target}')
    return {
        'wall_segment_count': 1,  # 兼容当前检查接口：现在表示一个连续碰撞网格
        'wall_triangle_count': len(triangles),
        'wall_collision_approximation': 'none',
        'all_wall_colliders_enabled': True,
        'peg_collider_enabled': True,
        'peg_rigidbody_absent': True,
        'hole_origin_world_m': measured.tolist(),
        'gripper_colliders_disabled_count': len(disabled),
        'hole_entrance_z_m': geom.HOLE_BASE_WORLD[2],
        'peg_diameter_mm': geom.PEG_DIAMETER_M*1000,
        'hole_diameter_mm': geom.HOLE_DIAMETER_M*1000,
        'hole_depth_mm': geom.HOLE_DEPTH_M*1000,
        'peg_length_mm': geom.PEG_LENGTH_M*1000,
    }


def quat_wxyz_to_rot(q):
    """Isaac Lab 2.3.1 body_link_quat_w 顺序为 w/x/y/z；别用 3.0 的文档。"""
    w, x, y, z = [float(v) for v in q]
    s = math.sqrt(w*w+x*x+y*y+z*z)
    if not math.isfinite(s) or s < 1e-10:
        raise RuntimeError('无效 link8 四元数')
    w, x, y, z = w/s, x/s, y/s, z/s
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ], dtype=float)


def smoothstep(u):
    """关节指令平滑插值，让实验主要验证连接关系而非冲击。"""
    u = min(1., max(0., float(u)))
    return u*u*(3-2*u)


@configclass
class FR3PegHoleSceneCfg(DirectRLEnvCfg):
    """这里只是 Isaac Lab 可运行的场景壳，不是 PPO 可训练的正式环境。"""
    decimation = DECIMATION
    # 预插入允许较长的控制序列（例如 60 mm 验证 950 步 = 47.5 s）。
    # 必须让 episode 时长覆盖整个诊断窗口，并额外留 100 个控制周期的余量；
    # 否则 DirectRLEnv 在约第 700 步自动截断/重置，报告会误读重置后的初始位姿。
    # 仅扩展工程诊断生命周期，不修改物理时间步长、关节控制或成功门槛。
    episode_length_s = (max(35.0, (args.steps + 100) * CTRL_DT)
                        if args.mode in ('ik-preinsert', 'ik-contact-probe') else 35.0)
    action_space = 7           # 测试专用 7 维占位；正式策略应采用3维法兰增量动作。
    observation_space = 14     # q(7) + dq(7)；**不包含真实孔或棒位置**。
    state_space = 0
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=SIM_DT, render_interval=DECIMATION)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=3., replicate_physics=True)
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path='/World/envs/env_.*/Robot',
        spawn=sim_utils.UsdFileCfg(usd_path=FR3_USD,
            activate_contact_sensors=(args.mode == 'ik-contact-probe')),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0., 0., 0.),
            joint_pos={
                'fr3_joint1':0., 'fr3_joint2':-0.3, 'fr3_joint3':0.,
                'fr3_joint4':-1.5, 'fr3_joint5':0., 'fr3_joint6':1.2,
                'fr3_joint7':0.
            },
        ),
        actuators={'all_joints':ImplicitActuatorCfg(
            joint_names_expr=['.*'], stiffness=KP, damping=KD,
        )},
    )


class FR3PegHoleSceneEnv(DirectRLEnv):
    cfg: FR3PegHoleSceneCfg

    def __init__(self, cfg:FR3PegHoleSceneCfg, render_mode=None, **kwargs):
        self.episode_truth = geom.sample_episode(args.seed)  # 构建场景用的特权真值
        if args.mount_obs_offset_mm is not None:
            # 纯环境随机化实验：只覆盖棒的局部XY，不影响孔位、安装角度、机器人q。
            # 绝对不向 get_rgbd_sensor_observation() 或颜色检测器注入该覆盖值。
            self.episode_truth['mount_xy_in_link8_m'] = [float(v)/1000.
                                                          for v in args.mount_obs_offset_mm]
        # 仅用于重力补偿诊断，独立于正式策略观测和旧 IK。
        self._gravity_last = {'enabled': False, 'command_nm': None, 'clip_count': 0,
                              'max_requested_nm': 0.0, 'max_command_nm': 0.0,
                              'joint_order_verified': False}
        self.usd_checks = {}
        self.tip_link_local_m = None
        self.axis_link_local = None
        super().__init__(cfg, render_mode, **kwargs)
        self.arm_ids, self.arm_names = self.robot.find_joints(ARM_NAMES)
        self.link8_ids, self.link8_names = self.robot.find_bodies('fr3_link8')
        if len(self.arm_ids)!=7 or len(self.link8_ids)!=1 or self.robot.num_joints!=9:
            raise RuntimeError(f'机器人结构异常：{self.robot.joint_names} / {self.robot.data.body_names}')
        self._anchor = self.robot.data.default_joint_pos.clone()
        self._ref = self._anchor.clone()
        self._pd_target = self._anchor.clone()
        self._bias = torch.zeros_like(self._anchor)
        self._step_number = 0
        self._ik_ref = self._anchor.clone()  # 仅 IK 工程测试模式使用的关节位置参考

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError('Omni USD stage 尚未建立')
        if int(self.scene.cfg.num_envs)!=1:
            raise RuntimeError('本版未实现多环境随机初始化；严禁把num_envs>1作为已验证')
        # 物理启动前附加碰撞；如果先启动 PhysX 再随意编辑 Collider，物理场景可能未同步。
        create_hole_in_env(stage, self.episode_truth)
        self.tip_link_local_m, self.axis_link_local = make_peg_on_link8(stage, self.episode_truth)
        # FR3 插入时棒只是 link8 的子碰撞形状。传感器只能绑父刚体，
        # 不能以 PegCollider 为独立刚体创建 ContactSensor。
        self.peg_contact_sensor = None
        self.rgbd_cameras = {}
        self.wrist_camera_mount = None  # 仅 RGBD 诊断使用的*固定相机外参*
        if args.mode == 'rgbd-smoke' or args.rgbd_nearhole:
            # 光照只在RGBD测试中启用；普通20mm接触与预插入基线的场景保持不变。
            light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.85, 0.85))
            light_cfg.func('/World/RGBD_Smoke_Light', light_cfg)
            UsdGeom.Xform.Define(stage, ENV_ROOT + '/Sensors')
        if args.mode == 'ik-contact-probe':
            link = stage.GetPrimAtPath(LINK8_PATH)
            if not link.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError('接触监测要求 link8 是刚体')
            if not link.HasAPI(PhysxSchema.PhysxContactReportAPI):
                raise RuntimeError('link8 没有 PhysxContactReportAPI，禁止物理插入')
        disabled = deactivate_factory_gripper_colliders(stage)
        self.usd_checks = inspect_collision_stage(stage, self.episode_truth, disabled)
        if args.mode != 'rgbd-smoke':
            print('[FR3_SCENE_USD_CHECK] '+json.dumps(self.usd_checks, ensure_ascii=False), flush=True)
        # 环境克隆必须发生在源环境已有完整几何之后。
        self.scene.clone_environments(copy_from_source=False)
        if self.device == 'cpu':
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations['robot']=self.robot
        if args.mode == 'rgbd-smoke' or args.rgbd_nearhole:
            if args.wrist_view_preset == 'legacy':
                self.wrist_camera_mount = {
                    'preset': 'legacy',
                    'local_pos_m': WRIST_CAMERA_LOCAL_POS_M,
                    'local_rot_wxyz': WRIST_CAMERA_LOCAL_ROT_WXYZ,
                    'source': 'original_fixed_camera_mount_for_AB_baseline',
                }
            else:
                # 重要：只从标准 FR3 USD link8 的初始刚体朝向求名义工具轴，
                # 严禁使用当前 episode 的 mount_xy、真实棒尖或随机孔中心。
                # 这与 make_peg_on_link8 的无扰动标称轴构造相同，
                # 但故意不调用任何返回了随机安装真值的接口。
                link = stage.GetPrimAtPath(LINK8_PATH)
                model_to_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(link)
                local_down = model_to_world.GetInverse().TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
                self.wrist_camera_mount = side_wrist_mount(
                    (float(local_down[0]), float(local_down[1]), float(local_down[2])),
                    args.wrist_view_preset)
            print('[FR3_WRIST_CAMERA_MOUNT] ' + json.dumps(self.wrist_camera_mount, ensure_ascii=False), flush=True)
            for name in RGBD_CAMERA_NAMES:
                is_wrist = name == 'wrist'
                eye = self.wrist_camera_mount['local_pos_m'] if is_wrist else RGBD_RIG[name][0]
                # top/oblique 在 /Sensors；wrist 是 link8 子节点，绝不挂在随机扰动的 ToolMount 下。
                # 只有外部相机通过 set_world_poses_from_view 瞄准固定工作区名义中心。
                cam = Camera(CameraCfg(
                    prim_path=f'{LINK8_PATH}/WristCamera' if is_wrist else f'{ENV_ROOT}/Sensors/{name}',
                    update_period=CTRL_DT, height=RGBD_HEIGHT, width=RGBD_WIDTH,
                    # 仅独立真值审计刷新腕部相机的世界位姿元数据；
                    # 不修改它的固定安装变换，也不使用真实孔/棒位姿控制相机。
                    # Isaac Lab 2.3.1 默认 False 会返回初始化时位姿。
                    update_latest_camera_pose=bool(is_wrist and args.diagnostic_truth_sidecar),
                    data_types=['rgb', 'distance_to_image_plane'],
                    depth_clipping_behavior='none',
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=24.0, horizontal_aperture=20.955,
                        clipping_range=(0.05, 2.0),
                    ),
                    offset=CameraCfg.OffsetCfg(
                        pos=eye,
                        rot=self.wrist_camera_mount['local_rot_wxyz'] if is_wrist else (1.0, 0.0, 0.0, 0.0),
                        convention='opengl'
                    ),
                ))
                self.rgbd_cameras[name] = cam
                self.scene.sensors[f'rgbd_{name}'] = cam
        if args.mode == 'ik-contact-probe':
            # 单源刚体→两种静态孔碰撞体。2.3.1 的过滤接口与独立夹具一致。
            self.peg_contact_sensor = ContactSensor(ContactSensorCfg(
                prim_path=LINK8_PATH, update_period=0.0, history_length=16,
                debug_vis=False,
                filter_prim_paths_expr=[WALL_PATH, HOLE_PATH+'/BottomPlate'],
            ))
            self.scene.sensors['peg_contact'] = self.peg_contact_sensor
        try:
            self.usd_export_stage=stage
        except Exception:
            pass

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids=self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        root=self.robot.data.default_root_state[env_ids].clone()
        root[:,:3]+=self.scene.env_origins[env_ids]
        q=self.robot.data.default_joint_pos[env_ids].clone()
        dq=self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(q, dq, None, env_ids)
        if hasattr(self, '_anchor'):
            self._anchor[env_ids]=q
            self._ref[env_ids]=q
            self._pd_target[env_ids]=q
            self._bias[env_ids]=0.
            self._step_number=0
            if hasattr(self, '_ik_ref'):
                self._ik_ref[env_ids]=q
        # 本版仅在新仿真进程启动前随机化一次；这里不修改运行中的静态孔USD。

    def _pre_physics_step(self, actions):
        if tuple(actions.shape)!=(self.num_envs,7) or not bool(torch.isfinite(actions).all().item()):
            raise RuntimeError('收到错误维度或非有限的测试动作')
        if bool(torch.any(actions!=0).item()):
            raise RuntimeError('本版只接收零占位动作，实际关节参考由冒烟测试的时间表给出')
        self._step_number+=1
        # IK 工程测试与原有 preview / joint-smoke 严格分离。
        # 外部 DLS 仅修改 _ik_ref；下面的关节位置驱动仍沿用已经通过装配测试的 PI/PD 结构。
        if args.mode in ('ik-smoke', 'ik-xy', 'ik-preinsert', 'ik-contact-probe'):
            self._ref = self._ik_ref.clone()
        else:
            progress=(smoothstep((self._step_number-HOLD_STEPS)/RAMP_STEPS)
                      if args.mode == 'joint-smoke' else 0.0)
            self._ref=self._anchor.clone()
            self._ref[:,self.arm_ids[0]]+=progress*J1_TARGET_SHIFT_RAD
        # 外环只用机器人关节角；不会使用孔位/棒安装真值。
        joint_error=self._ref[:,self.arm_ids]-self.robot.data.joint_pos[:,self.arm_ids]
        step=torch.clamp(KI*CTRL_DT*joint_error,
                         -MAX_BIAS_CHANGE_PER_STEP_RAD,MAX_BIAS_CHANGE_PER_STEP_RAD)
        self._bias[:,self.arm_ids]=torch.clamp(self._bias[:,self.arm_ids]+step,
                                              -MAX_BIAS_RAD,MAX_BIAS_RAD)
        # 对照试验的唯一干预项：预热阶段维持原有PI；切换到高空XY阶段后，
        # 关闭积分偏置对电机目标的作用，并清空其历史状态。
        # 该操作在固定高空进行；不改变IK数学、孔位、重置、KP/KD或安全判据。
        # 清零会带来一次关节目标突变，试验结果需同时检查切换瞬态。
        if (args.mode == 'ik-xy' and args.ik_xy_integral == 'zero_after_warmup'
                and self._step_number > 50):
            self._bias[:,self.arm_ids]=0.
        self._pd_target=self._ref.clone()
        self._pd_target[:,self.arm_ids]+=self._bias[:,self.arm_ids]

    def _apply_action(self):
        # 仍沿用原有隐式PD位置驱动和积分偏置，不更改任何控制增益。
        # 仅在工程诊断的 gravity-hold / ik-xy 中发送力矩前馈；正式策略模式绝不接入。
        # 注意：原动态A/B补丁只开放了命令行参数，却遗漏了此处早返回条件。
        self.robot.set_joint_position_target(self._pd_target)
        if (args.mode not in ('gravity-hold', 'ik-xy', 'ik-preinsert', 'ik-contact-probe')
                and not (args.mode == 'rgbd-smoke' and args.mount_obs_q_file is not None)):
            return
        n = int(self.robot.num_joints)
        if args.gravity_ff == 'off':
            # OFF也显式给零力矩，避免上次命令残留，保证开关对照一致。
            command = np.zeros(n, dtype=float)
            self._gravity_last = {'enabled': False, 'command_nm':command.tolist(),
                                  'clip_count':0, 'max_requested_nm':0.0,
                                  'max_command_nm':0.0, 'joint_order_verified':False}
        else:
            view = self.robot.root_physx_view
            getter = getattr(view, 'get_gravity_compensation_forces', None)
            if not callable(getter):
                raise RuntimeError('PhysX没有get_gravity_compensation_forces，拒绝猜测力矩')
            raw = getter()
            if isinstance(raw, torch.Tensor):
                raw = raw.detach().cpu().numpy()
            elif hasattr(raw, 'numpy'):
                raw = raw.numpy()
            # 同一ArticulationView中，NumPy索引对应PhysX DOF顺序。
            joint_names = list(map(str, self.robot.joint_names))
            view_names = getattr(view,'dof_names',None)
            verified = view_names is not None
            if verified and list(map(str,view_names)) != joint_names:
                raise RuntimeError('PhysX与Isaac Lab DOF名称顺序不同，不下发前馈')
            if not verified and n != 9:
                raise RuntimeError('PhysX不暴露DOF名称且关节数不是预期9，拒绝前馈')
            requested = extract_joint_gravity_forces(raw, n)
            limits = self.robot.data.joint_effort_limits[0].detach().cpu().numpy().astype(float)
            command, clipped = clipped_gravity_effort(requested,limits)
            self._gravity_last = {'enabled':True,'command_nm':command.tolist(),
                                  'clip_count':int(clipped),'max_requested_nm':float(np.max(np.abs(requested))),
                                  'max_command_nm':float(np.max(np.abs(command))),
                                  'joint_order_verified':bool(verified)}
        efforts = torch.as_tensor(command,dtype=self._pd_target.dtype,device=self.device).reshape(1,n)
        self.robot.set_joint_effort_target(efforts)
        # 只确认Isaac Lab的命令缓冲，并不把它当成实际电机输出力矩。
        cached = getattr(self.robot.data,'joint_effort_target',None)
        if cached is None:
            raise RuntimeError('无法读取joint_effort_target命令缓冲')
        readback = cached[0].detach().cpu().numpy().astype(float)
        if readback.shape != command.shape or not np.allclose(readback, command, atol=1e-4, rtol=0):
            raise RuntimeError('重力前馈力矩命令缓冲读回不一致')

    def _get_observations(self):
        # 明确观测白名单：真实孔位/安装偏差只能在评估用的函数中访问。
        q=self.robot.data.joint_pos[:,self.arm_ids]
        dq=self.robot.data.joint_vel[:,self.arm_ids]
        return {'policy':torch.cat([q,dq],dim=-1)}

    def _get_rewards(self):
        # 仅 gym 接口占位：不是插孔奖励，也不能训练真正插孔策略。
        return -torch.sum((self.robot.data.joint_pos[:,self.arm_ids]-self._ref[:,self.arm_ids]).square(),dim=-1)

    def _get_dones(self):
        bad=~torch.isfinite(self.robot.data.joint_pos).all(dim=-1)
        timeout=self.episode_length_buf>=self.max_episode_length-1
        return bad,timeout

    def _sync_wrist_camera_pose_for_diagnostic_capture(self):
        # 诊断采集前用 link8 当前物理位姿显式设置 WristCamera 世界位姿。
        # 仅使用 link8 位姿与固定安装外参；不读取孔中心、棒尖或随机化真值。
        # 只在 diagnostic_truth_sidecar 开启时运行，不进入普通 policy observation。
        if not bool(getattr(args, "diagnostic_truth_sidecar", False)):
            return
        if "wrist" not in self.rgbd_cameras or self.wrist_camera_mount is None:
            raise RuntimeError("WRIST_CAMERA_OR_MOUNT_NOT_INITIALIZED")
        if len(self.link8_ids) != 1:
            raise RuntimeError(f"LINK8_BODY_ID_INVALID: {self.link8_ids}")

        link_id = int(self.link8_ids[0])
        lp = self.robot.data.body_link_pos_w[:, link_id].clone()
        lq = self.robot.data.body_link_quat_w[:, link_id].clone()
        if tuple(lp.shape) != (1, 3) or tuple(lq.shape) != (1, 4):
            raise RuntimeError(f"LINK8_POSE_SHAPE_INVALID: {tuple(lp.shape)} {tuple(lq.shape)}")
        if not torch.isfinite(lp).all() or not torch.isfinite(lq).all():
            raise RuntimeError("LINK8_POSE_NONFINITE")

        local_p = torch.as_tensor(
            self.wrist_camera_mount["local_pos_m"], dtype=lp.dtype, device=lp.device
        ).reshape(1, 3)
        local_q = torch.as_tensor(
            self.wrist_camera_mount["local_rot_wxyz"], dtype=lq.dtype, device=lq.device
        ).reshape(1, 4)

        # scalar-first quaternion: rotate fixed camera offset into world coordinates.
        qv = lq[:, 1:4]
        t = 2.0 * torch.cross(qv, local_p, dim=-1)
        camera_p = lp + local_p + lq[:, 0:1] * t + torch.cross(qv, t, dim=-1)

        # q_camera_world = q_link8_world * q_camera_link8
        w, x, y, z = lq.unbind(dim=-1)
        a, b, c, d = local_q.unbind(dim=-1)
        camera_q = torch.stack((
            w*a - x*b - y*c - z*d,
            w*b + x*a + y*d - z*c,
            w*c - x*d + y*a + z*b,
            w*d + x*c - y*b + z*a,
        ), dim=-1)
        camera_q = camera_q / torch.linalg.vector_norm(
            camera_q, dim=-1, keepdim=True
        ).clamp_min(1.0e-12)

        wrist = self.rgbd_cameras["wrist"]
        frame_before = int(wrist.frame[0].item())
        # Isaac Lab 2.3.1:
        # Camera.set_world_poses() 默认通过 USD 后端写入。
        # 但 WristCamera 是动态 link8 的子节点，USD 父节点变换可能滞后。
        # 因此这里直接使用底层 XFormPrim View，并明确写入 Fabric。
        # camera_q 已经是 OpenGL convention，与原 Camera API 输入保持一致。
        wrist._view.set_world_poses(
            positions=camera_p,
            orientations=camera_q,
            usd=False,
        )

        # 只渲染，不推进物理时间；随后强制读取本次 render 的相机 annotator。
        self.sim.render()
        for camera in self.rgbd_cameras.values():
            # 推进传感器采样时钟一个 update_period，使缓存真正进入待更新状态。
            camera.update(float(camera.cfg.update_period), force_recompute=True)

        frame_after = int(wrist.frame[0].item())
        if frame_after <= frame_before:
            raise RuntimeError(
                f"WRIST_FRAME_NOT_ADVANCED_AFTER_SYNC: {frame_before}->{frame_after}"
            )
        print("[FR3_WRIST_EXPLICIT_SYNC] " + json.dumps({
            "status": "POSE_SET_AND_FRAME_UPDATED",
            "link8_world_pos_m": lp[0].detach().cpu().tolist(),
            "camera_target_world_pos_m": camera_p[0].detach().cpu().tolist(),
            "frame_before": frame_before,
            "frame_after": frame_after,
            "mount_preset": self.wrist_camera_mount.get("preset"),
            "diagnostic_only": True,
        }, ensure_ascii=False), flush=True)

    def get_rgbd_sensor_observation(self):
        """传感器白名单：仅 q/dq 和三台 Camera 的 RGB/深度，不读取孔/棒真值。

        此函数是未来学生 policy 的候选接口，但本阶段只做冒烟测试：
        不训练、不用相机估计孔心、不替代既有 engineering-oracle 控制器。
        返回 torch Tensor；数据不会调用 measure_peg_tip_oracle()、USD Xform 或 PhysX 场景查询。
        """
        if not (args.mode == 'rgbd-smoke' or args.rgbd_nearhole) or set(self.rgbd_cameras) != set(RGBD_CAMERA_NAMES):
            raise RuntimeError('RGBD_OBSERVATION_NOT_AVAILABLE')
        obs = {'proprio_q_dq': torch.cat((
            self.robot.data.joint_pos[:, self.arm_ids],
            self.robot.data.joint_vel[:, self.arm_ids],
        ), dim=-1).clone()}
        for name, cam in self.rgbd_cameras.items():
            output = cam.data.output
            if 'rgb' not in output or 'distance_to_image_plane' not in output:
                raise RuntimeError(f'{name}: 缺少RGB或深度帧，请检查--enable_cameras')
            obs[f'{name}_rgb'] = output['rgb'].clone()
            obs[f'{name}_depth_m'] = output['distance_to_image_plane'].clone()
        return obs

    def configure_fixed_rgbd_views(self):
        """使用不随 seed 变化的世界系固定相机位姿，不使用随机 hole_center。"""
        if not (args.mode == 'rgbd-smoke' or args.rgbd_nearhole):
            raise RuntimeError('仅RGBD诊断可设置固定世界相机')
        for name, (eye, target) in RGBD_RIG.items():
            cam = self.rgbd_cameras[name]
            eye_t = torch.tensor([eye], dtype=torch.float32, device=self.device)
            target_t = torch.tensor([target], dtype=torch.float32, device=self.device)
            cam.set_world_poses_from_view(eyes=eye_t, targets=target_t)

    def capture_rgbd_visual_only(self, stage_label, root_dir):
        """保存 Oracle 轨迹上的 RGB-D 诊断帧；学生观测与私有真值严格分离。

        公开帧目录只含 RGB、原始深度、相机内参/健康状态和本体 q/dq；
        若显式启用 --diagnostic-truth-sidecar，世界几何真值与 Fabric 相机外参
        另存到 run 根目录的 _privileged_truth_only/，绝不写入帧目录。
        """
        if not args.rgbd_nearhole or stage_label not in ('high_xy', 'descend_25'):
            raise RuntimeError('RGBD_VISUAL_CAPTURE_NOT_ALLOWED')

        # 仅诊断采集前同步腕部相机；普通 observation 路径保持不变。
        self._sync_wrist_camera_pose_for_diagnostic_capture()
        obs = self.get_rgbd_sensor_observation()
        # 单调时钟标记本次 RGB-D observation 的读取时刻；只用于离线时序审计。
        rgbd_observation_monotonic_ns = time.monotonic_ns()
        output = {}
        folder = root_dir / 'visual_only_oracle_driven_not_student_data' / stage_label
        folder.mkdir(parents=True, exist_ok=True)

        q_now = as_finite_list(self.robot.data.joint_pos[0, self.arm_ids])
        dq_now = as_finite_list(self.robot.data.joint_vel[0, self.arm_ids])

        if stage_label == 'descend_25':
            # 关节编码器参考值仅用于离线复现实验姿态，不属于策略输入。
            pose_file = folder / 'arm_q_reference.json'
            pose_file.write_text(json.dumps({
                'type': 'offline_camera_observability_joint_reference',
                'seed': int(args.seed),
                'stage': 'descend_25',
                'arm_joint_names': ARM_NAMES,
                'arm_q_rad': q_now,
                'arm_dq_rad_s': dq_now,
                'controller_used_oracle_to_reach_pose': True,
                'not_policy_input': True,
            }, ensure_ascii=False, indent=2), encoding='utf-8')
            output['diagnostic_reference_q_file'] = str(pose_file)

        frame_camera_report = {}
        for name in RGBD_CAMERA_NAMES:
            camera = self.rgbd_cameras[name]
            rgb = obs[f'{name}_rgb'][0].detach().cpu().numpy().copy()
            dep = obs[f'{name}_depth_m'][0].detach().cpu().numpy().copy()
            health = inspect_rgbd_frame(rgb, dep)

            frame_idx = int(camera.frame[0].item())
            initial_idx = int(getattr(self, '_rgbd_initial_frame_counter', {}).get(name, 0))
            previous_idx = getattr(self, '_rgbd_last_capture_frame', {}).get(name)
            advanced = frame_idx > initial_idx and (
                previous_idx is None or frame_idx > int(previous_idx)
            )
            health['camera_frame_counter'] = frame_idx
            health['frame_counter_initial'] = initial_idx
            health['frame_counter_since_previous_capture'] = (
                None if previous_idx is None else frame_idx - int(previous_idx)
            )
            health['frame_counter_advances'] = bool(advanced)

            # camera.data.pos_w 在 Fabric 模式下可能是初始化时位姿；
            # 这里只保留为诊断元数据，离线评分必须使用私有侧文件中的 Fabric pose。
            health['camera_data_pos_w_m_metadata_only'] = as_finite_list(
                camera.data.pos_w[0].detach().cpu().numpy()
            )
            intrinsic_k = camera.data.intrinsic_matrices[0].detach().cpu().numpy()
            if intrinsic_k.shape != (3, 3) or not np.isfinite(intrinsic_k).all():
                raise RuntimeError(f'{name}: CAMERA_INTRINSICS_INVALID')
            health['intrinsics_3x3_px'] = as_finite_list(intrinsic_k)

            prim_path = str(camera.cfg.prim_path)
            health['sensor_parent'] = prim_path.rsplit('/', 1)[0]
            if name == 'wrist':
                health['wrist_mount_preset'] = self.wrist_camera_mount['preset']
                health['configured_link8_local_pos_m'] = list(self.wrist_camera_mount['local_pos_m'])
                health['configured_link8_local_rot_wxyz'] = list(self.wrist_camera_mount['local_rot_wxyz'])
                health['wrist_mount_source'] = self.wrist_camera_mount['source']
                health['pose_source'] = 'rigid_link8_fixed_offset_not_peg_mount'
            else:
                health['configured_eye_world_m'] = list(RGBD_RIG[name][0])
                health['configured_look_at_world_m'] = list(RGBD_RIG[name][1])
                health['pose_source'] = 'fixed_workspace_calibration_not_oracle'

            health['calibration_status'] = 'configured_not_extrinsic_accuracy_verified'
            if not advanced:
                health['healthy'] = False
                health.setdefault('issues', []).append('CAMERA_FRAME_COUNTER_NOT_ADVANCING')
            health['files'] = save_rgbd_frame(folder, name, rgb, dep)
            frame_camera_report[name] = health
            output[name] = health
            self._rgbd_last_capture_frame[name] = frame_idx

        frame_report = {
            'format': 'FR3_RGBD_FRAME_REPORT_V1',
            'seed': int(args.seed),
            'stage': stage_label,
            'diagnostic_only': True,
            'contains_oracle_truth': False,
            'not_policy_training_data': True,
            'controller_used_oracle_to_reach_pose': True,
            'sensor_observation_keys': sorted(obs.keys()),
            'proprio_q_arm_rad': q_now,
            'proprio_dq_arm_rad_s': dq_now,
            'cameras': frame_camera_report,
        }
        (folder / 'report.json').write_text(
            json.dumps(frame_report, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        output['frame_report'] = str(folder / 'report.json')

        # 只在显式诊断开关下导出私有真值；该文件与 RGB-D 样本物理分目录。
        if args.diagnostic_truth_sidecar:
            self.write_rgbd_truth_sidecar(
                stage_label, folder, frame_camera_report['wrist'],
                rgbd_observation_monotonic_ns=rgbd_observation_monotonic_ns,
            )

        return output

    def write_rgbd_truth_sidecar(
        self, stage_label, frame_dir, wrist_frame_report,
        rgbd_observation_monotonic_ns=None,
    ):
        """保存与 RGB-D 采集相邻时刻的私有真值及多来源相机位姿审计。

        本函数只读，不推进仿真、不修改相机/机器人状态，不向 observation 返回真值。
        Fabric usd=False 仍是原有评分外参；其他来源只作为诊断对照，不替代它。
        所有额外来源均独立 try/except，接口不支持时记录错误，不中断原有采集。
        """
        if not args.diagnostic_truth_sidecar or not args.rgbd_nearhole:
            raise RuntimeError('PRIVATE_RGBD_TRUTH_EXPORT_NOT_AUTHORIZED')

        def _as_numpy(value):
            if hasattr(value, 'detach'):
                value = value.detach().cpu().numpy()
            elif hasattr(value, 'numpy'):
                value = value.numpy()
            return np.asarray(value, dtype=float)

        def _pose_arrays(pos, quat):
            p = _as_numpy(pos).reshape(-1, 3)[0]
            q = _as_numpy(quat).reshape(-1, 4)[0]
            if not np.isfinite(p).all() or not np.isfinite(q).all():
                raise RuntimeError('POSE_NONFINITE')
            return p, q

        def _read_view_pose(view, usd):
            p, q = view.get_world_poses(usd=usd)
            return _pose_arrays(p, q)

        def _read_usd_matrix(stage_obj, prim_path):
            prim = stage_obj.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                raise RuntimeError(f'USD_PRIM_MISSING: {prim_path}')
            matrix = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
            return [[float(matrix[r][c]) for c in range(4)] for r in range(4)]

        camera = self.rgbd_cameras['wrist']
        camera_view = getattr(camera, '_view', None)
        if camera_view is None or not hasattr(camera_view, 'get_world_poses'):
            raise RuntimeError('FABRIC_CAMERA_VIEW_UNAVAILABLE')

        # 记录读取开始时刻、帧计数与环境步计数。此函数内部不调用 env.step()/sim.step()。
        probe_start_ns = time.monotonic_ns()
        try:
            frame_before = int(camera.frame[0].item())
        except Exception:
            frame_before = None
        try:
            episode_step = int(self.episode_length_buf[0].item())
        except Exception:
            episode_step = None
        try:
            common_step = int(getattr(self, 'common_step_counter'))
        except Exception:
            common_step = None

        # 保留原有 PhysX link8 真值来源与 Fabric usd=False 评分路径。
        peg_truth = self.measure_peg_tip_oracle()
        physx_read_ns = time.monotonic_ns()
        p_fabric, q_fabric = _read_view_pose(camera_view, usd=False)
        fabric_read_ns = time.monotonic_ns()

        link_pos = np.asarray(peg_truth['link8_world_xyz_m'], dtype=float)
        link_quat = np.asarray(peg_truth['link8_world_quat_wxyz'], dtype=float)
        R_link = quat_wxyz_to_rot(link_quat)
        local_pos = np.asarray(self.wrist_camera_mount['local_pos_m'], dtype=float)
        local_quat = np.asarray(self.wrist_camera_mount['local_rot_wxyz'], dtype=float)
        R_local = quat_wxyz_to_rot(local_quat)
        expected_pos = link_pos + R_link @ local_pos
        expected_rot = R_link @ R_local
        fabric_rot = quat_wxyz_to_rot(q_fabric)
        position_error_mm = float(np.linalg.norm(p_fabric - expected_pos) * 1000.0)
        cosine = float(np.clip((np.trace(expected_rot.T @ fabric_rot) - 1.0) / 2.0, -1.0, 1.0))
        rotation_error_deg = float(math.degrees(math.acos(cosine)))

        # 相对变换：若相机刚性固定在 link8，下列值应接近配置的 local mount。
        relative_pos = R_link.T @ (p_fabric - link_pos)
        relative_rot = R_link.T @ fabric_rot
        relative_rot_error_cos = float(np.clip(
            (np.trace(R_local.T @ relative_rot) - 1.0) / 2.0, -1.0, 1.0
        ))
        relative_rotation_error_deg = float(math.degrees(math.acos(relative_rot_error_cos)))

        pose_sources = {
            'fabric_usd_false': {
                'status': 'OK',
                'position_world_m': p_fabric.tolist(),
                'quaternion_world_wxyz': q_fabric.tolist(),
                'sample_monotonic_ns': fabric_read_ns,
            },
            'physx_link8': {
                'status': 'OK',
                'position_world_m': link_pos.tolist(),
                'quaternion_world_wxyz': link_quat.tolist(),
                'sample_monotonic_ns': physx_read_ns,
            },
            'camera_data_pos_w': {'status': 'NOT_READ'},
            'camera_get_world_poses_ros': {'status': 'NOT_READ'},
            'fabric_usd_true': {'status': 'NOT_READ'},
            'usd_xform_cache_camera': {'status': 'NOT_READ'},
            'usd_xform_cache_link8': {'status': 'NOT_READ'},
        }

        # 对照 1：Camera.data.pos_w（已知可能滞后，仅记录，绝不用于评分）。
        try:
            sensor_pos = _as_numpy(camera.data.pos_w[0]).reshape(3)
            pose_sources['camera_data_pos_w'] = {
                'status': 'OK', 'position_world_m': sensor_pos.tolist(),
                'sample_monotonic_ns': time.monotonic_ns(),
            }
        except Exception as exc:
            pose_sources['camera_data_pos_w'] = {
                'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'
            }

        # 对照 2：Camera Sensor 公共 API 的 ROS convention 结果。
        try:
            if not hasattr(camera, 'get_world_poses'):
                raise RuntimeError('CAMERA_GET_WORLD_POSES_UNAVAILABLE')
            p_ros, q_ros = camera.get_world_poses(convention='ros')
            p_ros, q_ros = _pose_arrays(p_ros, q_ros)
            pose_sources['camera_get_world_poses_ros'] = {
                'status': 'OK', 'position_world_m': p_ros.tolist(),
                'quaternion_world_ros_wxyz': q_ros.tolist(),
                'sample_monotonic_ns': time.monotonic_ns(),
                'note': 'ROS convention; orientation is not directly compared to USD OpenGL quaternion',
            }
        except Exception as exc:
            pose_sources['camera_get_world_poses_ros'] = {
                'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'
            }

        # 对照 3：同一个 XFormPrimView 的 USD 后端位姿。
        try:
            p_usd, q_usd = _read_view_pose(camera_view, usd=True)
            pose_sources['fabric_usd_true'] = {
                'status': 'OK', 'position_world_m': p_usd.tolist(),
                'quaternion_world_wxyz': q_usd.tolist(),
                'sample_monotonic_ns': time.monotonic_ns(),
            }
        except Exception as exc:
            pose_sources['fabric_usd_true'] = {
                'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'
            }

        # 对照 4：USD XformCache。只记录矩阵，不把缓存位姿当作动态真值。
        try:
            stage_obj = omni.usd.get_context().get_stage()
            camera_prim_path = str(camera.cfg.prim_path)
            pose_sources['usd_xform_cache_camera'] = {
                'status': 'OK', 'matrix_world_row_major': _read_usd_matrix(stage_obj, camera_prim_path),
                'sample_monotonic_ns': time.monotonic_ns(),
            }
            pose_sources['usd_xform_cache_link8'] = {
                'status': 'OK', 'matrix_world_row_major': _read_usd_matrix(stage_obj, LINK8_PATH),
                'sample_monotonic_ns': time.monotonic_ns(),
            }
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            for key in ('usd_xform_cache_camera', 'usd_xform_cache_link8'):
                if pose_sources[key]['status'] == 'NOT_READ':
                    pose_sources[key] = {'status': 'ERROR', 'error': error}

        try:
            frame_after = int(camera.frame[0].item())
        except Exception:
            frame_after = None
        probe_end_ns = time.monotonic_ns()

        episode = self.episode_truth
        sidecar = {
            'format': 'FR3_RANDOM20_TRUTH_V1',
            'diagnostic_only': True,
            'never_student_observation': True,
            'seed': int(args.seed),
            'stage': stage_label,
            'camera_frame_counter': int(wrist_frame_report['camera_frame_counter']),
            'wrist_preset': self.wrist_camera_mount['preset'],
            'camera_pose_source': 'IsaacLab_XFormPrimView_get_world_poses_usd_false_Fabric',
            'camera_pose_convention': 'USD_OpenGL_X_right_Y_up_negative_Z_forward',
            'fabric_wrist_camera_pos_world_m': p_fabric.tolist(),
            'fabric_wrist_camera_quat_world_usd_wxyz': q_fabric.tolist(),
            'link8_world_xyz_m': link_pos.tolist(),
            'link8_world_quat_wxyz': link_quat.tolist(),
            'camera_link8_local_pos_m': local_pos.tolist(),
            'camera_link8_local_quat_wxyz': local_quat.tolist(),
            'camera_mount_position_error_mm': position_error_mm,
            'camera_mount_rotation_error_deg': rotation_error_deg,
            'peg_tip_world_m': peg_truth['tip_world_xyz_m'],
            'peg_axis_toward_hole_world_unit': peg_truth['peg_axis_world_xyz'],
            'hole_opening_center_world_m': episode['hole_center_world_m'],
            'hole_axis_toward_inside_world_unit': [0.0, 0.0, -1.0],
            'randomization_private_only': {
                'hole_xy_offset_m': episode['hole_xy_offset_m'],
                'mount_xy_in_link8_m': episode['mount_xy_in_link8_m'],
                'mount_roll_pitch_deg': episode['mount_roll_pitch_deg'],
            },
            'source': 'runtime_PhysX_link8_plus_episode_USD_mount_and_fixed_hole_geometry',
            'pose_sync_audit': {
                'format': 'FR3_WRIST_POSE_SYNC_AUDIT_V1',
                'diagnostic_only': True,
                'no_simulation_step_performed': True,
                'rgbd_observation_monotonic_ns': rgbd_observation_monotonic_ns,
                'probe_start_monotonic_ns': probe_start_ns,
                'physx_link8_read_monotonic_ns': physx_read_ns,
                'fabric_read_monotonic_ns': fabric_read_ns,
                'rgbd_to_physx_read_delay_ms': (
                    None if rgbd_observation_monotonic_ns is None else
                    (physx_read_ns - rgbd_observation_monotonic_ns) / 1e6
                ),
                'rgbd_to_fabric_read_delay_ms': (
                    None if rgbd_observation_monotonic_ns is None else
                    (fabric_read_ns - rgbd_observation_monotonic_ns) / 1e6
                ),
                'physx_to_fabric_read_delay_ms': (fabric_read_ns - physx_read_ns) / 1e6,
                'probe_end_monotonic_ns': probe_end_ns,
                'probe_duration_ms': (probe_end_ns - probe_start_ns) / 1e6,
                'episode_length_step': episode_step,
                'common_step_counter': common_step,
                'rgbd_report_frame_counter': int(wrist_frame_report['camera_frame_counter']),
                'camera_frame_counter_before_probe': frame_before,
                'camera_frame_counter_after_probe': frame_after,
                'camera_frame_counter_unchanged_during_probe': (
                    frame_before is not None and frame_after is not None and frame_before == frame_after
                ),
                'camera_frame_counter_matches_rgbd_report': (
                    frame_after is not None and frame_after == int(wrist_frame_report['camera_frame_counter'])
                ),
                'pose_sources': pose_sources,
                'fabric_relative_to_physx_link8': {
                    'position_link8_local_m': relative_pos.tolist(),
                    'rotation_link8_local_matrix': relative_rot.tolist(),
                    'position_error_from_configured_mount_mm': float(
                        np.linalg.norm(relative_pos - local_pos) * 1000.0
                    ),
                    'rotation_error_from_configured_mount_deg': relative_rotation_error_deg,
                },
                'physx_link8_sample_source': 'IsaacLab_articulation_data_body_link_pos_w_and_body_link_quat_w',
                'timestamp_clock': 'time.monotonic_ns_same_process_only',
            },
        }

        # run_dir/_privileged_truth_only 与 RGB-D frame_dir 分离，禁止递归当作学生样本。
        run_root = frame_dir.parent.parent.parent
        private_dir = run_root / '_privileged_truth_only'
        private_dir.mkdir(parents=True, exist_ok=True)
        private_file = private_dir / f'{frame_dir.parent.parent.name}_{stage_label}.json'
        private_file.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        print('[FR3_RANDOM20_PRIVATE_TRUTH] ' + str(private_file), flush=True)
        print('[FR3_WRIST_POSE_SYNC_AUDIT] ' + json.dumps({
            'stage': stage_label,
            'frame': sidecar['pose_sync_audit']['rgbd_report_frame_counter'],
            'frame_unchanged_during_probe': sidecar['pose_sync_audit']['camera_frame_counter_unchanged_during_probe'],
            'fabric_mount_error_mm': round(position_error_mm, 3),
            'fabric_mount_rotation_error_deg': round(rotation_error_deg, 4),
            'probe_duration_ms': round(sidecar['pose_sync_audit']['probe_duration_ms'], 3),
            'output': str(private_file),
        }, ensure_ascii=False), flush=True)

    def sample_peg_contact_forces(self):
        """读取 link8 接触报告：实时值与最近16个传感器更新样本的峰值。

        注意：报告的法向接触力不是安装了六维力传感器的测量值。
        0N 可意味着同轴无接触，并不能单独证明感知链路已经验证。
        """
        sensor = getattr(self, 'peg_contact_sensor', None)
        if sensor is None:
            raise RuntimeError('CONTACT_SENSOR_NOT_CONFIGURED')
        sensor.update(CTRL_DT, force_recompute=True)
        data = sensor.data
        mat = getattr(data, 'force_matrix_w', None)
        history = getattr(data, 'force_matrix_w_history', None)
        net = getattr(data, 'net_forces_w_history', None)
        # v2.3.1 接口：矩阵 1x1x2x3，历史 1xTx1x2x3。
        if mat is None or tuple(mat.shape) != (1,1,2,3):
            raise RuntimeError('CONTACT_FILTER_MATRIX_INVALID: expected 1x1x2x3')
        if history is None or history.ndim != 5 or tuple(history.shape[2:]) != (1,2,3):
            raise RuntimeError('CONTACT_HISTORY_INVALID: expected 1xTx1x2x3')
        if net is None or net.ndim != 4 or tuple(net.shape[2:]) != (1,3):
            raise RuntimeError('CONTACT_NET_HISTORY_INVALID')
        fm = history[0,:,0].detach().cpu().numpy().astype(float)
        nm = net[0,:,0].detach().cpu().numpy().astype(float)
        current = mat[0,0].detach().cpu().numpy().astype(float)
        if not np.isfinite(fm).all() or not np.isfinite(nm).all() or not np.isfinite(current).all():
            raise RuntimeError('CONTACT_FORCE_NONFINITE')
        return {
            'wall_force_N':float(np.max(np.linalg.norm(fm[:,0,:],axis=1))),
            'bottom_force_N':float(np.max(np.linalg.norm(fm[:,1,:],axis=1))),
            'net_force_N':float(np.max(np.linalg.norm(nm,axis=1))),
            'wall_current_N':float(np.linalg.norm(current[0])),
            'bottom_current_N':float(np.linalg.norm(current[1])),
            'sensor_history_steps':int(fm.shape[0]),
            'sample_is_valid':True,
        }

    def measure_peg_tip_oracle(self):
        """仅供 JSON 验收用真值，不放进 policy 观测；实际来自 PhysX link8 pose。

        这项计算还不能取代真实杆—孔接触报告。
        """
        j=self.link8_ids[0]
        pos=np.asarray(self.robot.data.body_link_pos_w[0,j].detach().cpu(),dtype=float)
        quat=np.asarray(self.robot.data.body_link_quat_w[0,j].detach().cpu(),dtype=float)
        rot=quat_wxyz_to_rot(quat)
        tip=pos+rot@self.tip_link_local_m
        axis=rot@self.axis_link_local
        tilt=math.degrees(math.acos(float(np.clip(np.dot(axis,[0,0,-1]),-1,1))))
        xy=np.asarray(self.episode_truth['hole_center_world_m'][:2])
        radial_mm=float(np.linalg.norm(tip[:2]-xy)*1000)
        depth_mm=float((geom.HOLE_BASE_WORLD[2]-tip[2])*1000)
        return {'link8_world_xyz_m':as_finite_list(pos),
                'link8_world_quat_wxyz':as_finite_list(quat),
                'tip_world_xyz_m':as_finite_list(tip),
                'peg_axis_world_xyz':as_finite_list(axis),
                'tilt_from_world_down_deg':tilt,
                'tip_radial_offset_from_hole_mm':radial_mm,
                'tip_depth_mm_signed':depth_mm}



def run_ik_preinsert(u, env, action, report, tip_jacobian_from_com, dls_step):
    """仅验证 DLS IK 控制链：将棒尖移动到孔口上方25mm，不允许进入孔内。

    【特权信息边界】
    这里使用 hole_center_world_m 作为工程诊断目标，属于受限的 Oracle。
    不参与 policy 观测、不训练 BC/RL、不输出“任务成功率”。

    【安全逻辑】
    1) 机器人前 50 个控制周期稳定保持原姿态。
    2) 末端误差通过 PhysX Jacobian 的 link8 COM 参考点换算到棒尖。
    3) 每周期期望移动 <=2mm，每关节参考增量 <=0.008rad。
    4) 若棒尖过低、关节状态异常或雅可比异常，立即停止。
    5) 目标是孔口上方25mm，绝不命令真正插孔；避免把本脚本当物理验收。
    """
    import csv
    from fr3_sim import geometry as geometry_cfg

    warmup = 50
    goal = np.array(u.episode_truth['hole_center_world_m'],dtype=float)
    goal[2] += 0.025  # 25mm above hole; no contact should be required in this stage
    hole_entrance_z = float(u.episode_truth['hole_center_world_m'][2])
    tip_entrance_guard_z = hole_entrance_z + 0.012  # protective stop above hole, not collision allowance
    body_id = int(u.link8_ids[0])
    arm_ids = list(map(int,u.arm_ids))
    rows=[]
    reasons=[]
    held=0
    initial_dist=None
    jac_report=None
    last_dls=None
    n_bodies=len(u.robot.data.body_names)
    if u.robot.is_fixed_base is False:
        raise RuntimeError('本测试要求 FR3 固定基座；Jacobian 行索引不能用于浮动基座')
    for k in range(1,args.steps+1):
        before=u.measure_peg_tip_oracle()
        tip=np.asarray(before['tip_world_xyz_m'],dtype=float)
        axis=np.asarray(before['peg_axis_world_xyz'],dtype=float)
        dist_mm=float(np.linalg.norm(goal-tip)*1000)
        if initial_dist is None:
            initial_dist=dist_mm
        if tip[2]<tip_entrance_guard_z:
            reasons.append('SAFETY_Z_GUARD')
            break
        q=u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
        dq=u.robot.data.joint_vel[0,u.arm_ids].detach().cpu().numpy().astype(float)
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            reasons.append('NONFINITE_JOINT_STATE')
            break
        if float(np.max(np.abs(dq))) > 2.0:
            reasons.append('EXCESSIVE_JOINT_SPEED')
            break
        if k > warmup:
            jac=u.robot.root_physx_view.get_jacobians()
            if isinstance(jac,torch.Tensor):
                jac=jac.detach().cpu().numpy()
            else:
                jac=np.asarray(jac)
            if jac.ndim!=4 or jac.shape[0]!=1 or jac.shape[2]!=6 or jac.shape[3]!=u.robot.num_joints:
                raise RuntimeError(f'PhysX Jacobian 形状不符合 FR3 预期：{jac.shape}')
            if jac.shape[1]==n_bodies-1:
                jac_id=body_id-1
            elif jac.shape[1]==n_bodies:
                jac_id=body_id
            else:
                raise RuntimeError(f'Jacobians body count {jac.shape[1]} 与 n_bodies {n_bodies} 不一致')
            if not 0<=jac_id<jac.shape[1]:
                raise RuntimeError(f'非法 link8 Jacobian 行索引 {jac_id}')
            j=jac[0,jac_id][:,arm_ids].astype(float)
            com=u.robot.data.body_com_pos_w[0,body_id].detach().cpu().numpy().astype(float)
            jtip=tip_jacobian_from_com(j,tip,com)
            if jac_report is None:
                jac_report={
                    'physx_jacobian_shape':list(jac.shape),
                    'link8_data_body_index':body_id,
                    'link8_jacobian_index':jac_id,
                    'arm_joint_names':u.arm_names,
                    'tip_com_lever_mm':float(np.linalg.norm(tip-com)*1000),
                }
            # 同时约束棒尖位置和棒轴朝下（只修正可观测的棒轴 tilt）。
            # 该轴来自工程诊断真值，不能进入正式策略接口。
            dq_command,last_dls=dls_step(jtip,tip,axis,goal,
                                        max_xyz_step_m=0.002,max_joint_step_rad=0.008)
            # 关节限位仅使用 Isaac Lab 公开缓存的 joint_pos_limits（如无则 fail closed）。
            limits=u.robot.data.soft_joint_pos_limits[0,u.arm_ids].detach().cpu().numpy().astype(float)
            if limits.shape!=(7,2) or not np.isfinite(limits).all():
                raise RuntimeError('无法读取7个关节的软限位，不允许继续运行IK')
            lower=limits[:,0]+0.035
            upper=limits[:,1]-0.035
            if (lower>=upper).any():
                raise RuntimeError('关节安全限位区间错误')
            target_q=np.clip(q+dq_command,lower,upper)
            if not np.isfinite(target_q).all():
                raise RuntimeError('IK 关节参考存在NaN/Inf')
            u._ik_ref[0,u.arm_ids]=torch.as_tensor(target_q,device=u.device,dtype=u._ik_ref.dtype)
        else:
            # 稳定期不下发位移命令。
            u._ik_ref[0,u.arm_ids]=u._anchor[0,u.arm_ids]
        if dist_mm<=2.0 and before['tilt_from_world_down_deg']<=2.0 and k>warmup:
            held+=1
        else:
            held=0
        if k==1 or k%10==0 or held>=10:
            rows.append({'step':k,'t_s':k*CTRL_DT,
                        'tip_x_m':float(tip[0]),'tip_y_m':float(tip[1]),'tip_z_m':float(tip[2]),
                        'goal_distance_mm':dist_mm,
                        'tip_depth_mm_signed':float(before['tip_depth_mm_signed']),
                        'tilt_deg':float(before['tilt_from_world_down_deg']),
                        'max_abs_joint_speed_rad_s':float(np.max(np.abs(dq))),
                        'ik_step_max_joint_rad':float(last_dls['dq_max_rad']) if last_dls is not None else 0.0})
        if held>=10:
            reasons.append('TARGET_HELD_10_STEPS')
            break
        env.step(action)
    after=u.measure_peg_tip_oracle()
    final=np.asarray(after['tip_world_xyz_m'],dtype=float)
    final_dist=float(np.linalg.norm(goal-final)*1000)
    success=(len(reasons)>0 and reasons[-1]=='TARGET_HELD_10_STEPS'
             and final_dist<=2.0 and after['tilt_from_world_down_deg']<=2.0
             and final[2]>=tip_entrance_guard_z)
    if not reasons:
        reasons.append('MAX_STEPS_WITHOUT_CONVERGENCE')
    csv_path=args.output.parent/'ik_preinsert_trace.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return {
        'status':'PASS_IK_PREINSERT_ONLY' if success else 'NEEDS_IK_REVIEW',
        'reason':reasons[-1],
        'experiment_type':'fr3_dls_ik_preinsert_only',
        'uses_oracle_target_FOR_ENGINEERING_DIAGNOSTICS':True,
        'NOT_physical_insertion':True,'NOT_policy_test':True,
        'hole_target_world_xyz_m':u.episode_truth['hole_center_world_m'],
        'preinsert_tip_goal_world_xyz_m':goal.tolist(),
        'safety_guard_above_hole_mm':12.0,
        'first_tip_goal_error_mm':initial_dist,
        'final_tip_distance_mm':final_dist,
        'final_tilt_deg':float(after['tilt_from_world_down_deg']),
        'final_tip_depth_mm_signed':float(after['tip_depth_mm_signed']),
        'final_tip_world_xyz_m':after['tip_world_xyz_m'],
        'steps_executed':k,
        'jacobian_audit':jac_report,
        'latest_dls':last_dls,
        'trace_csv':str(csv_path),
    }



def run_ik_xy_only(u, env, action):
    """高空水平对准的独立工程诊断。不允许下降到孔口或接触；不训练策略。

    与历史控制器的关系：复用位置优先的数学方法，不复用写死的目标高度、
    旧世界坐标孔位规则、接触阈值或临时补丁。真值只由本测试程序提供给诊断目标。

    安全原则：以预热后的实际棒尖高度作为水平保持高度，整个过程不得朝孔口
    下探；如果发生大幅下降、倾斜、关节超速，立即 fail-closed。
    """
    import csv
    from fr3_sim.ik_math import tip_jacobian_from_com
    from fr3_sim.control.ik import position_first_ik_step

    warmup = 50
    hole = np.asarray(u.episode_truth['hole_center_world_m'], dtype=float)
    body_id = int(u.link8_ids[0])
    arm_ids = list(map(int, u.arm_ids))
    body_count = len(u.robot.data.body_names)
    goal = None
    z_reference = None
    trace = []
    # 只记录诊断信息，不改变 IK 参考角、关节驱动目标、增益或安全线。
    # 每条记录对应一次真实 env.step()，对照雅可比预测与 PhysX 实际位移。
    diagnostic_trace = []
    stop_reason = None
    held = 0
    jac_audit = None
    last_solver = None
    closest_xy = float('inf')
    no_progress_steps = 0
    # 逐周期跟踪重力前馈幅值与饱和，而不是仅看终止时最后一个周期。
    ff_peak_nm = 0.0
    ff_clipped_cycles = 0
    if not u.robot.is_fixed_base:
        raise RuntimeError('该诊断仅支持固定基座FR3')
    for k in range(1, args.steps+1):
        pose = u.measure_peg_tip_oracle()
        tip = np.asarray(pose['tip_world_xyz_m'], dtype=float)
        axis = np.asarray(pose['peg_axis_world_xyz'], dtype=float)
        q = u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
        qvel = u.robot.data.joint_vel[0,u.arm_ids].detach().cpu().numpy().astype(float)
        # 采样操作本身不会给机器人施加新动作。以下临时变量仅供记录。
        jac_tip_for_audit = None
        q_ref_for_audit = None
        bias_before = u._bias[0,u.arm_ids].detach().cpu().numpy().astype(float).copy()
        if k == warmup+1:
            z_reference = float(tip[2])
            goal = np.array([hole[0],hole[1],z_reference],dtype=float)
            if z_reference < hole[2]+0.12:
                stop_reason = 'UNSAFE_START_HEIGHT'; break
        if k > warmup:
            if tip[2] < max(hole[2]+0.12, z_reference-0.025):
                stop_reason = 'XY_STAGE_Z_GUARD'; break
            if pose['tilt_from_world_down_deg'] > 10.:
                stop_reason = 'XY_STAGE_TILT_GUARD'; break
            if not np.isfinite(q).all() or not np.isfinite(qvel).all():
                stop_reason = 'NONFINITE_JOINT_STATE'; break
            if float(np.max(np.abs(qvel))) > 2.0:
                stop_reason = 'EXCESSIVE_JOINT_SPEED'; break
            jac = u.robot.root_physx_view.get_jacobians()
            jac = jac.detach().cpu().numpy() if isinstance(jac,torch.Tensor) else np.asarray(jac)
            if jac.ndim != 4 or jac.shape[0] != 1 or jac.shape[2] != 6 or jac.shape[3] != u.robot.num_joints:
                raise RuntimeError(f'PhysX Jacobian shape非法：{jac.shape}')
            if jac.shape[1] == body_count-1: jac_id=body_id-1
            elif jac.shape[1] == body_count: jac_id=body_id
            else: raise RuntimeError('Jacobian body数与link8索引不符')
            jac_com = jac[0,jac_id][:,arm_ids].astype(float)
            com=u.robot.data.body_com_pos_w[0,body_id].detach().cpu().numpy().astype(float)
            jac_tip=tip_jacobian_from_com(jac_com,tip,com)
            if jac_audit is None:
                jac_audit={'physx_jacobian_shape':list(jac.shape),
                           'link8_body_index':body_id,'link8_jacobian_index':jac_id,
                           'tip_com_lever_mm':float(np.linalg.norm(tip-com)*1000)}
            limits=u.robot.data.soft_joint_pos_limits[0,u.arm_ids].detach().cpu().numpy().astype(float)
            q_ref,last_solver=position_first_ik_step(jac_tip,tip,axis,goal,q,limits,
                max_cartesian_step_m=0.002,max_joint_step_rad=0.008)
            jac_tip_for_audit = jac_tip.copy()
            q_ref_for_audit = q_ref.copy()
            u._ik_ref[0,u.arm_ids]=torch.as_tensor(q_ref,device=u.device,dtype=u._ik_ref.dtype)
            xy_error_mm=float(np.linalg.norm(tip[:2]-goal[:2])*1000)
            z_error_mm=abs(float(tip[2]-z_reference))*1000
            if xy_error_mm < closest_xy-0.15:
                closest_xy = xy_error_mm; no_progress_steps = 0
            else: no_progress_steps += 1
            if no_progress_steps > 100 and xy_error_mm>2.:
                stop_reason = 'XY_STALL'; break
            if xy_error_mm<=2. and z_error_mm<=3. and pose['tilt_from_world_down_deg']<=2.:
                held+=1
            else: held=0
            if held>=10:
                stop_reason='XY_HELD_10_STEPS'; break
        else:
            u._ik_ref[0,u.arm_ids]=u._anchor[0,u.arm_ids]
            xy_error_mm=float(np.linalg.norm(tip[:2]-hole[:2])*1000)
            z_error_mm=0.
        if k==1 or k%10==0 or (k>warmup and held>=5):
            trace.append({'step':k,'t_s':k*CTRL_DT,'tip_x_m':float(tip[0]),
                'tip_y_m':float(tip[1]),'tip_z_m':float(tip[2]),
                'xy_error_mm':xy_error_mm,'z_error_mm':z_error_mm,
                'tilt_deg':float(pose['tilt_from_world_down_deg']),
                'max_joint_speed_rad_s':float(np.max(np.abs(qvel))),
                'solver_joint_step_rad':last_solver['max_joint_step_rad'] if last_solver else 0.})
        env.step(action)
        ff_peak_nm = max(ff_peak_nm, float(u._gravity_last['max_command_nm']))
        if int(u._gravity_last['clip_count']) > 0:
            ff_clipped_cycles += 1
        # 对比两种预测：
        # (1) J·(q_ref-q)：IK 希望机器人运动的方向；
        # (2) J·(q_after-q)：关节实际移动时，雅可比预测的棒尖位移；
        # 再与 PhysX 更新后的棒尖真实位移比较。若 (2) 与真实位移偏差大，
        # 优先检查雅可比索引、COM/TCP 杠杆臂、坐标系和状态读取时序；
        # 若 (2) 匹配真实位移但 (1) 不匹配，优先检查伺服跟踪/积分偏置。
        if k >= warmup:
            post_pose = u.measure_peg_tip_oracle()
            tip_after = np.asarray(post_pose['tip_world_xyz_m'], dtype=float)
            q_after = u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
            bias_after = u._bias[0,u.arm_ids].detach().cpu().numpy().astype(float)
            motor_target = u._pd_target[0,u.arm_ids].detach().cpu().numpy().astype(float)
            measured_xyz = (tip_after - tip) * 1000.
            q_actual_step = q_after - q
            if jac_tip_for_audit is not None:
                linear_jac = jac_tip_for_audit[:3, :]
                commanded_xyz = linear_jac @ (q_ref_for_audit - q) * 1000.
                jac_actual_xyz = linear_jac @ q_actual_step * 1000.
                q_ref_error = float(np.max(np.abs(q_ref_for_audit - q_after)))
                motor_ref_error = float(np.max(np.abs(motor_target - q_ref_for_audit)))
                jac_residual = float(np.linalg.norm(measured_xyz - jac_actual_xyz))
            else:
                commanded_xyz = np.full(3, np.nan)
                jac_actual_xyz = np.full(3, np.nan)
                q_ref_error = float('nan')
                motor_ref_error = float('nan')
                jac_residual = float('nan')
            record = {
                'step': k,
                'phase': 'ik_xy' if k > warmup else 'warmup_end',
                'measured_dx_mm': float(measured_xyz[0]),
                'measured_dy_mm': float(measured_xyz[1]),
                'measured_dz_mm': float(measured_xyz[2]),
                'Jdq_ref_dx_mm': float(commanded_xyz[0]),
                'Jdq_ref_dy_mm': float(commanded_xyz[1]),
                'Jdq_ref_dz_mm': float(commanded_xyz[2]),
                'Jdq_actual_dx_mm': float(jac_actual_xyz[0]),
                'Jdq_actual_dy_mm': float(jac_actual_xyz[1]),
                'Jdq_actual_dz_mm': float(jac_actual_xyz[2]),
                'Jdq_actual_residual_mm': jac_residual,
                'max_abs_dq_actual_rad': float(np.max(np.abs(q_actual_step))),
                'max_abs_q_ref_minus_q_after_rad': q_ref_error,
                'max_abs_motor_target_minus_ik_ref_rad': motor_ref_error,
                'max_abs_bias_before_rad': float(np.max(np.abs(bias_before))),
                'max_abs_bias_after_rad': float(np.max(np.abs(bias_after))),
                'gravity_ff_command_max_nm': float(u._gravity_last['max_command_nm']),
                'gravity_ff_clip_count': int(u._gravity_last['clip_count']),
                'tip_z_before_m': float(tip[2]),
                'tip_z_after_m': float(tip_after[2]),
                'xy_error_after_mm': float(np.linalg.norm(tip_after[:2] - hole[:2]) * 1000.),
                'z_error_after_mm': abs(float(tip_after[2] - z_reference)) * 1000. if z_reference is not None else float('nan'),
            }
            diagnostic_trace.append(record)
    if stop_reason is None: stop_reason='MAX_STEPS_WITHOUT_CONVERGENCE'
    final=u.measure_peg_tip_oracle()
    final_xyz=np.asarray(final['tip_world_xyz_m'],dtype=float)
    xy_final_mm=float(np.linalg.norm(final_xyz[:2]-hole[:2])*1000)
    height_error_mm=float(abs(final_xyz[2]-z_reference)*1000) if z_reference is not None else None
    success=(stop_reason=='XY_HELD_10_STEPS' and xy_final_mm<=2. and
             height_error_mm is not None and height_error_mm<=3. and
             final['tilt_from_world_down_deg']<=2. and final_xyz[2]>=hole[2]+0.12)
    path=args.output.parent/'ik_xy_trace.csv'
    if trace:
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(trace[0].keys()))
            writer.writeheader(); writer.writerows(trace)
    # 单独存储高频审计轨迹，不覆盖之前的控制轨迹文件。
    diag_path = args.output.parent / 'ik_xy_diagnostics.csv'
    if diagnostic_trace:
        with diag_path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(diagnostic_trace[0].keys()))
            writer.writeheader(); writer.writerows(diagnostic_trace)
    # ON组若整段运行仍未产生任何重力力矩，视为控制链路未生效，立即失败而不是输出伪A/B结果。
    if args.gravity_ff == 'on' and ff_peak_nm <= 1e-6:
        raise RuntimeError('ik-xy: gravity-ff on但全程前馈力矩为零，拒绝输出无效A/B报告')
    return {
        'status':'PASS_IK_XY_ONLY' if success else 'NEEDS_IK_XY_REVIEW',
        'reason':stop_reason,
        'experiment_type':'fr3_safe_height_xy_alignment_only',
        'uses_oracle_target_FOR_ENGINEERING_DIAGNOSTICS':True,
        'NOT_physical_insertion':True,'NOT_policy_test':True,
        'no_intended_descent':True,'warmup_control_steps':warmup,
        'hole_xy_target_world_m':hole[:2].tolist(),
        'constant_height_goal_m':float(z_reference) if z_reference is not None else None,
        'min_allowed_tip_clearance_mm':120.,
        'final_tip_xy_error_mm':xy_final_mm,
        'final_tip_height_error_mm':height_error_mm,
        'final_tilt_deg':float(final['tilt_from_world_down_deg']),
        'steps_executed':k,'jacobian_audit':jac_audit,'latest_solver':last_solver,
        'trace_csv':str(path),
        'ik_xy_diagnostic_csv':str(diag_path) if diagnostic_trace else None,
        'diagnostic_only_no_control_changes':args.ik_xy_integral == 'baseline',
        'ik_xy_integral_mode':args.ik_xy_integral,
        'gravity_ff_mode':args.gravity_ff,
        'gravity_ff_max_command_nm_last':float(u._gravity_last['max_command_nm']),
        'gravity_ff_clip_count_last':int(u._gravity_last['clip_count']),
        'gravity_ff_peak_command_nm':float(ff_peak_nm),
        'gravity_ff_clipped_control_cycles':int(ff_clipped_cycles),
        'gravity_ff_joint_order_verified':bool(u._gravity_last['joint_order_verified']),
    }

def run_ik_preinsert_staged(u, env, action):
    """分阶段预插入工程诊断：先在高空保持高度对准XY，再分阶段降低目标高度。

    严格边界：
    * 本程序调用 measure_peg_tip_oracle()，使用真实孔位与随机安装位姿，**仅供底层工程诊断**。
    * 不调用旧射线定位、不读取视觉结果、不训练模型、不定义正式策略成功率。
    * 本轮可指定120/60/25mm中的一个独立终点；25mm仍在孔口上方，不接触/不插入。
    * 未配置独立接触传感器，因此不能凭此实验声称「零接触」已由力传感验证。
    """
    import csv
    from fr3_sim.ik_math import tip_jacobian_from_com
    from fr3_sim.control.ik import position_first_ik_step
    from fr3_sim.control.preinsert_schedule import (
        STAGES, check_stage_safety, passed_stage, target_for_stage, bounded_descent_target
    )
    from fr3_sim.control.preinsert_profile import VerticalProfile, strict_terminal_hold_ready
    from fr3_sim.control.high_xy_profile import HighXYProfile
    from fr3_sim.control.preinsert_schedule import Stage
    from fr3_sim.control.contact_guard import EntryLimits, check_entry_guard, entry_hold_ready

    if args.gravity_ff != 'on':
        raise RuntimeError('本预插入诊断强制需要已经验证的重力前馈，禁止无补偿自动继续')
    if not u.robot.is_fixed_base:
        raise RuntimeError('预插入诊断仅允许固定基座 FR3')

    contact_probe = args.mode == 'ik-contact-probe'
    # 诊断模式单独选择目标插入深度。20mm直接从25mm上方低速连续下插，
    # 不再插入额外的5/10mm静止阶段；原2mm探针仍原样作为默认。
    # 深度上限目标+1mm只是超深紧急保护，不是成功容差。
    target_depth_mm = float(args.entry_stop_depth_mm) if contact_probe else 2.0
    entry_limits = EntryLimits(target_depth_mm=target_depth_mm,
                               maximum_depth_mm=target_depth_mm+1.0)
    entry_stage_name = f'entry_probe_{args.entry_stop_depth_mm}'
    stages = (STAGES + (Stage(entry_stage_name, -target_depth_mm, 0.5, 0.5, 1.0,
                              0.75, 1.0),) if contact_probe else STAGES)
    hole = np.asarray(u.episode_truth['hole_center_world_m'], dtype=float)
    body_id = int(u.link8_ids[0])
    arm_ids = list(map(int, u.arm_ids))
    body_count = len(u.robot.data.body_names)
    warmup = 50
    stage_index = -1  # -1为预热；0为保持高空XY对准；后续为下降台阶。
    xy_realign_paused = False
    xy_realign_cycles = 0
    vertical_profile = VerticalProfile() if args.preinsert_guidance == 'profiled' else None
    high_xy_profile = HighXYProfile() if args.high_xy_profile else None
    prev_tip_xy = None
    prev_tip_z = None
    z_high = None
    held = 0
    current_stage_entry_step = None
    trace = []
    milestones = []
    stop_reason = 'MAX_STEPS_WITHOUT_PREINSERT'
    max_ff_nm = 0.0
    clipped_cycles = 0
    peak_contact = {'net_force_N':0.0, 'wall_force_N':0.0, 'bottom_force_N':0.0}
    contact_valid_samples = 0
    # 单次连续下插过程的只读经过深度标记：绝非停留点或放行条件。
    depth_crossings = []
    depth_checkpoint_mm = (2.0, 5.0, 10.0) if contact_probe and args.entry_stop_depth_mm == 20 else ()
    rgbd_visual_audit = {}  # 与特权几何报告分离，仅保存照片与健康状态，不保存真值标签。
    # 无接触传感器数据时不能继续下插。0N只有正确传感器返回的合法数值。
    last_solver = None
    k = 0

    for k in range(1, args.steps + 1):
        pose = u.measure_peg_tip_oracle()
        tip = np.asarray(pose['tip_world_xyz_m'], dtype=float)
        axis = np.asarray(pose['peg_axis_world_xyz'], dtype=float)
        tilt = float(pose['tilt_from_world_down_deg'])
        # 实测下行速度来自连续两个物理反馈帧，而不是 IK 的期望速度。
        # 首周期尚无上一帧时记为0；0.05s是实际控制周期。
        measured_v_down_mm_s = (0.0 if prev_tip_z is None else
                                (prev_tip_z - float(tip[2])) * 1000.0 / CTRL_DT)
        prev_tip_z = float(tip[2])
        measured_xy_speed_mm_s = (0.0 if prev_tip_xy is None else
                                 float(np.linalg.norm(tip[:2] - prev_tip_xy)) * 1000.0 / CTRL_DT)
        prev_tip_xy = tip[:2].copy()
        q = u.robot.data.joint_pos[0, u.arm_ids].detach().cpu().numpy().astype(float)
        dq = u.robot.data.joint_vel[0, u.arm_ids].detach().cpu().numpy().astype(float)

        if k == warmup + 1:
            z_high = float(tip[2])
            if z_high < hole[2] + 0.12:
                stop_reason = 'UNSAFE_XY_START_HEIGHT'
                break
            stage_index = 0
            current_stage_entry_step = k
        if stage_index >= 0:
            stage = stages[stage_index]
            stage_goal = target_for_stage(hole, z_high, stage)
            # FR3_OFFAXIS_RGBD_HOLDOUT_V1: 调整“诊断目标”，绝不移动真实孔，也不读取估计器。
            # 从高空开始保持同一 XY 偏移，以确保下降过程不出现突变跳转。
            # 本测试在孔口上方25mm停止，不尝试接触或插孔。
            if args.offaxis_eval_offset_mm is not None:
                stage_goal[:2] += np.asarray(args.offaxis_eval_offset_mm, dtype=float) / 1000.0
            goal = stage_goal.copy()
            control_label = 'direct'
            evaluated_stage_name = stage.name  # 该周期真正求解的阶段，不能在切换后错标为下一阶段
            evaluated_target_z = float(stage_goal[2])
            xy_error_mm = float(np.linalg.norm(tip[:2] - stage_goal[:2]) * 1000.)
            z_error_mm = float((tip[2] - stage_goal[2]) * 1000.)
            speed = float(np.max(np.abs(dq)))
            contact_sample = u.sample_peg_contact_forces() if contact_probe else None
            if contact_sample is not None:
                contact_valid_samples += 1
                for name in peak_contact:
                    peak_contact[name] = max(peak_contact[name], contact_sample[name])
            if stage.name.startswith('entry_probe_'):
                guard_reason = check_entry_guard(
                    clearance_mm=(tip[2]-hole[2])*1000.0, xy_error_mm=xy_error_mm,
                    tilt_deg=tilt, v_down_mm_s=measured_v_down_mm_s, joint_speed_rad_s=speed,
                    net_force_N=contact_sample['net_force_N'],
                    wall_force_N=contact_sample['wall_force_N'],
                    bottom_force_N=contact_sample['bottom_force_N'], limits=entry_limits)
            else:
                guard_reason = check_stage_safety(stage, tip, hole, z_high, xy_error_mm, tilt, speed)
                if contact_sample is not None and guard_reason is None:
                    # 无接触区仍应全部为0；若有意外接触立即中止。
                    if contact_sample['bottom_force_N'] >= entry_limits.max_bottom_force_N:
                        guard_reason = 'EARLY_BOTTOM_CONTACT_ABORT'
                    elif contact_sample['net_force_N'] >= entry_limits.max_force_N:
                        guard_reason = 'EARLY_CONTACT_FORCE_ABORT'
            if guard_reason is not None:
                stop_reason = guard_reason
                break
            # profiled 属于新增的受控下降实验，不修改旧 direct/bounded 路线。
            # 若实际垂直速度超过30mm/s（高于12mm/s参考上限），尽早安全中止，
            # 不等到位置已经越过阶段目标10mm才发现问题。
            if args.preinsert_guidance == 'profiled' and stage.clearance_mm is not None:
                if measured_v_down_mm_s > (entry_limits.max_down_speed_mm_s if stage.name.startswith('entry_probe_') else 30.0):
                    stop_reason = 'ACTUAL_DESCENT_SPEED_GUARD'
                    break
            if args.preinsert_guidance == 'bounded':
                goal, xy_realign_paused, control_label = bounded_descent_target(
                    hole, tip, z_high, stage, xy_error_mm, xy_realign_paused
                )
                if xy_realign_paused:
                    xy_realign_cycles += 1
            # A/B 实验：仅当显式启用时，以有状态的 XY 速度/加速度参考替代遥远孔中心。
            # 高度目标始终是原 high_xy 的 z_high；保留原位置优先IK、重力前馈与25mm漂移保护。
            # 这里计算的是参考运动，不是实际速度安全认证；异常仍由原硬保护中止。
            high_xy_diag = {}
            if high_xy_profile is not None and stage.name == 'high_xy':
                if high_xy_profile.xy_ref_m is None:
                    high_xy_profile.reset(tip[:2])
                xy_ref, high_xy_diag = high_xy_profile.next_target(
                    actual_xy_m=tip[:2], final_xy_m=stage_goal[:2], dt_s=CTRL_DT)
                goal[:2] = xy_ref
                control_label = 'profiled_high_xy'
            profile_diag = {}
            if args.preinsert_guidance == 'profiled' and stage.clearance_mm is not None:
                if vertical_profile.z_ref_m is None:
                    vertical_profile.reset(float(tip[2]))
                if xy_realign_paused and xy_error_mm <= 1.0:
                    xy_realign_paused = False
                elif (not xy_realign_paused) and xy_error_mm >= 2.0:
                    xy_realign_paused = True
                if xy_realign_paused:
                    xy_realign_cycles += 1
                ref_z, profile_diag = vertical_profile.next_target(
                    actual_z_m=float(tip[2]), final_z_m=float(stage_goal[2]),
                    dt_s=CTRL_DT, pause_descent=xy_realign_paused,
                )
                goal[2] = ref_z
                control_label = 'profiled_xy_pause' if xy_realign_paused else 'profiled_descent'
            jac_raw = u.robot.root_physx_view.get_jacobians()
            jac = (jac_raw.detach().cpu().numpy() if isinstance(jac_raw, torch.Tensor)
                   else np.asarray(jac_raw))
            if jac.ndim != 4 or jac.shape[0] != 1 or jac.shape[2] != 6 or jac.shape[3] != u.robot.num_joints:
                raise RuntimeError(f'PhysX Jacobian 维度异常：{jac.shape}')
            if jac.shape[1] == body_count - 1:
                jac_id = body_id - 1
            elif jac.shape[1] == body_count:
                jac_id = body_id
            else:
                raise RuntimeError('PhysX Jacobian 的刚体索引与 link8 不匹配')
            jac_com = jac[0, jac_id][:, arm_ids].astype(float)
            com = u.robot.data.body_com_pos_w[0, body_id].detach().cpu().numpy().astype(float)
            jac_tip = tip_jacobian_from_com(jac_com, tip, com)
            limits = u.robot.data.soft_joint_pos_limits[0, u.arm_ids].detach().cpu().numpy().astype(float)
            q_ref, last_solver = position_first_ik_step(
                jac_tip, tip, axis, goal, q, limits,
                max_cartesian_step_m=0.002, max_joint_step_rad=0.008,
            )
            u._ik_ref[0, u.arm_ids] = torch.as_tensor(q_ref, device=u.device, dtype=u._ik_ref.dtype)
            hold_ok = passed_stage(stage, xy_error_mm, z_error_mm, tilt)
            if stage.name.startswith('entry_probe_'):
                hold_ok = entry_hold_ready(
                    clearance_mm=(tip[2]-hole[2])*1000.0,
                    xy_error_mm=xy_error_mm, tilt_deg=tilt,
                    actual_v_down_mm_s=measured_v_down_mm_s,
                    reference_v_down_mm_s=float(profile_diag['v_ref_down_mm_s']),
                    reference_z_error_mm=(vertical_profile.z_ref_m-stage_goal[2])*1000.0,
                    limits=entry_limits,
                )
            elif args.preinsert_guidance == 'profiled' and stage.name in ('descend_120', 'descend_60', 'descend_25'):
                # 三个无接触终点均使用同一严格静止保持门槛，不因距离孔口更近而放宽。
                # 不改变 IK 或下降轨迹，只改变验收条件，并连续保持 10 个控制周期。
                ref_speed_mm_s = float(profile_diag['v_ref_down_mm_s'])
                ref_z_error_mm = float((vertical_profile.z_ref_m - stage_goal[2]) * 1000.0)
                hold_ok = strict_terminal_hold_ready(
                    z_error_mm=z_error_mm, xy_error_mm=xy_error_mm, tilt_deg=tilt,
                    actual_v_down_mm_s=measured_v_down_mm_s,
                    reference_v_down_mm_s=ref_speed_mm_s,
                    reference_z_error_mm=ref_z_error_mm,
                )
            elif args.preinsert_guidance == 'profiled':
                # 原方案只核查Z速度；有状态XY实验额外要求横向实际/参考速度都已停稳，
                # 防止仅在目标容差内短暂停留、横向仍在运动就切换下降阶段。
                hold_ok = hold_ok and abs(measured_v_down_mm_s) <= 3.0
                if high_xy_profile is not None:
                    hold_ok = (hold_ok and measured_xy_speed_mm_s <= 1.0
                               and float(high_xy_diag['xy_ref_speed_mm_s']) <= 0.5)
            if hold_ok:
                held += 1
            else:
                held = 0
            if held >= 10:
                if args.rgbd_nearhole and stage.name in ('high_xy', 'descend_25'):
                    rgbd_visual_audit[stage.name] = u.capture_rgbd_visual_only(
                        stage.name, args.output.parent)
                milestones.append({
                    'stage': stage.name, 'completed_step': k,
                    'tip_clearance_mm': float((tip[2] - hole[2]) * 1000.),
                    'xy_error_mm': xy_error_mm,
                    'z_error_mm': z_error_mm,
                    'tilt_deg': tilt,
                })
                if stage.name == entry_stage_name:
                    # 无论2mm还是20mm，都是特权真值几何停稳候选，绝非物理成功率。
                    stop_reason = f'ENTRY_{args.entry_stop_depth_mm}MM_GEOMETRY_HELD_10_STEPS'
                    break
                if (not contact_probe and args.preinsert_guidance == 'profiled'
                        and stage.clearance_mm == args.preinsert_stop_clearance_mm):
                    # 达到指定终点后立即停止，下一更低的阶段需要独立验收。
                    stop_reason = f'PROFILED_DESCEND_{args.preinsert_stop_clearance_mm}_HELD_10_STEPS'
                    break
                if stage_index == len(stages) - 1:
                    stop_reason = 'PREINSERT_25MM_HELD_10_STEPS'
                    break
                # 前一阶段已实际停稳，下一阶段开始时从当前实测高度重启速度参考。
                # 这样不会把上阶段的内部轨迹状态隐式带到下一个高度区间。
                if args.preinsert_guidance == 'profiled' and vertical_profile is not None:
                    if contact_probe and stage.name == 'descend_25':
                        # 从已验证25mm稳定位置才允许进入真正的孔口接触区。
                        # 4mm/s、20mm/s²比无接触预插入更保守，禁止无保护惯性下降。
                        vertical_profile = VerticalProfile(
                            v_max_m_s=0.004, accel_m_s2=0.020, decel_m_s2=0.020,
                            braking_buffer_m=0.002, max_ref_lead_m=0.001)
                    vertical_profile.reset(float(tip[2]))
                stage_index += 1
                xy_realign_paused = False
                current_stage_entry_step = k + 1
                held = 0
        else:
            u._ik_ref[0, u.arm_ids] = u._anchor[0, u.arm_ids]
            xy_error_mm = float(np.linalg.norm(tip[:2] - hole[:2]) * 1000.)
            z_error_mm = 0.0
            speed = float(np.max(np.abs(dq)))
            evaluated_stage_name = 'warmup'
            evaluated_target_z = None
            control_label = 'warmup'
            goal = None

        # 在动作执行前记录实际状态。采样频率：每个 0.05s 控制周期。
        record = {
            'step': k, 't_s': round(k * CTRL_DT, 5),
            'stage': evaluated_stage_name,
            'stage_entry_step': current_stage_entry_step,
            'target_clearance_mm': None if evaluated_target_z is None else float((evaluated_target_z - hole[2]) * 1000.),
            'tip_x_m': float(tip[0]), 'tip_y_m': float(tip[1]), 'tip_z_m': float(tip[2]),
            'tip_clearance_mm': float((tip[2] - hole[2]) * 1000.),
            'command_clearance_mm': None if goal is None else float((goal[2]-hole[2])*1000.),
            'control_label': control_label,
            'xy_realign_paused': int(xy_realign_paused),
            'actual_xy_speed_mm_s': measured_xy_speed_mm_s,
            'xy_reference_speed_mm_s': high_xy_diag.get('xy_ref_speed_mm_s') if stage_index >= 0 else None,
            'xy_reference_lead_mm': high_xy_diag.get('xy_ref_lead_mm') if stage_index >= 0 else None,
            'xy_error_mm': xy_error_mm, 'signed_z_error_mm': z_error_mm,
            'tilt_deg': tilt, 'max_abs_joint_speed_rad_s': speed,
            'gravity_ff_nm': float(u._gravity_last['max_command_nm']),
            'gravity_ff_clip_count': int(u._gravity_last['clip_count']),
            'ik_predicted_step_mm': None if last_solver is None else last_solver['predicted_cart_step_mm'],
            'actual_v_down_mm_s': measured_v_down_mm_s,
            'reference_v_down_mm_s': profile_diag.get('v_ref_down_mm_s') if stage_index >= 0 else None,
            'reference_lead_mm': profile_diag.get('z_ref_lead_mm') if stage_index >= 0 else None,
            'contact_net_peak_N': (contact_sample['net_force_N'] if contact_probe and stage_index >= 0 else None),
            'contact_wall_peak_N': (contact_sample['wall_force_N'] if contact_probe and stage_index >= 0 else None),
            'contact_bottom_peak_N': (contact_sample['bottom_force_N'] if contact_probe and stage_index >= 0 else None),
        }
        trace.append(record)
        _, _, terminated, truncated, _ = env.step(action)
        if args.rgbd_nearhole:
            u.get_rgbd_sensor_observation()  # 仅观测诊断：让RGBD每步更新，不参与任何IK控制
        if bool(terminated.any().item()) or bool(truncated.any().item()):
            stop_reason = 'UNEXPECTED_ENV_TERMINATION_OR_RESET'
            break
        if not bool(u._gravity_last['enabled']):
            raise RuntimeError('重力前馈没有真实下发，拒绝继续执行预插入')
        max_ff_nm = max(max_ff_nm, float(u._gravity_last['max_command_nm']))
        if int(u._gravity_last['clip_count']) > 0:
            clipped_cycles += 1
            stop_reason = 'GRAVITY_FF_TORQUE_CLIPPED'
            break
        if contact_probe:
            # 0.05s整周期运动后再次获取接触历史峰值（更新节奏还需实测核对），
            # 在下一条动作执行之前停机；失效/缺失直接异常，不能忽略。
            after_contact = u.sample_peg_contact_forces()
            contact_valid_samples += 1
            for name in peak_contact:
                peak_contact[name] = max(peak_contact[name], after_contact[name])
            if after_contact['bottom_force_N'] >= entry_limits.max_bottom_force_N:
                stop_reason = 'POST_STEP_BOTTOM_CONTACT_ABORT'
                break
            if after_contact['net_force_N'] >= entry_limits.max_force_N:
                stop_reason = 'POST_STEP_CONTACT_FORCE_ABORT'
                break
            if stage_index >= 0 and stages[stage_index].name == entry_stage_name:
                # 每次物理步之后读实际棒尖，不使用期望轨迹冒充实际深度。
                # 仅记录2/5/10mm穿越，不改变下降参考，禁止以此判定成功。
                post = u.measure_peg_tip_oracle()
                depth_mm = (hole[2] - float(post['tip_world_xyz_m'][2]))*1000.0
                for checkpoint in depth_checkpoint_mm:
                    if depth_mm >= checkpoint and all(e['depth_mark_mm'] != checkpoint
                                                       for e in depth_crossings):
                        depth_crossings.append({
                            'depth_mark_mm':checkpoint, 'first_crossing_step':k,
                            'actual_depth_mm':depth_mm,
                            'net_contact_peak_N':float(peak_contact['net_force_N']),
                            'wall_contact_peak_N':float(peak_contact['wall_force_N']),
                            'bottom_contact_peak_N':float(peak_contact['bottom_force_N']),
                        })

    if max_ff_nm <= 1e-6:
        raise RuntimeError('重力前馈命令始终为0，本次实验无效')
    # 终止时必须重新读取 PhysX 状态，避免把最近一次动作前的状态当最终值。
    final_pose = u.measure_peg_tip_oracle()
    final_xyz = np.asarray(final_pose['tip_world_xyz_m'], dtype=float)
    final_clearance_mm = float((final_xyz[2] - hole[2]) * 1000.)
    final_xy_error_mm = float(np.linalg.norm(final_xyz[:2] - hole[:2]) * 1000.)
    final_tilt = float(final_pose['tilt_from_world_down_deg'])
    # 当前报告原本是在判定周期动作下发前结束，必须以最后实际采样的速度为准。
    # 注意：这仍是 50ms 间隔的运动估计，不能代替长时间静置或力接触验收。
    final_measured_v_down_mm_s = float(measured_v_down_mm_s)
    final_ref_v_down_mm_s = (float(vertical_profile.v_ref_down_m_s) * 1000.0
                             if vertical_profile is not None else None)
    final_target_mm = (-entry_limits.target_depth_mm if contact_probe else
                       args.preinsert_stop_clearance_mm if args.preinsert_guidance == 'profiled' else 120)
    final_ref_z_error_mm = (float((vertical_profile.z_ref_m - (hole[2] + final_target_mm / 1000.0)) * 1000.0)
                            if vertical_profile is not None and vertical_profile.z_ref_m is not None else None)
    # 有阶段完成标志不够：终点也必须满足「参考不再下降 + 实际几乎静止」。
    terminal_state_ok = bool(
        args.preinsert_guidance == 'profiled'
        and final_ref_v_down_mm_s is not None and final_ref_z_error_mm is not None
        and strict_terminal_hold_ready(
            z_error_mm=final_clearance_mm - final_target_mm,
            xy_error_mm=final_xy_error_mm, tilt_deg=final_tilt,
            actual_v_down_mm_s=final_measured_v_down_mm_s,
            reference_v_down_mm_s=final_ref_v_down_mm_s,
            reference_z_error_mm=final_ref_z_error_mm,
        )
    )
    # 终点严格复核：必须真实到位并停稳，且阶段顺序完整，没有越级。
    profile_stages = ['high_xy', 'descend_120']
    if args.preinsert_stop_clearance_mm in (60, 25):
        profile_stages.append('descend_60')
    if args.preinsert_stop_clearance_mm == 25:
        profile_stages.append('descend_25')
    profile_success = bool(
        not contact_probe
        and args.preinsert_guidance == 'profiled'
        and stop_reason == f'PROFILED_DESCEND_{args.preinsert_stop_clearance_mm}_HELD_10_STEPS'
        and [e['stage'] for e in milestones] == profile_stages
        and terminal_state_ok
        and clipped_cycles == 0
        and final_clearance_mm >= 15.0
    )
    success = bool(
        stop_reason == 'PREINSERT_25MM_HELD_10_STEPS'
        and len(milestones) == len(STAGES)
        and final_clearance_mm >= 15.0
        and abs(final_clearance_mm - 25.0) <= 2.0
        and final_xy_error_mm <= 1.0
        and final_tilt <= 2.0
        and clipped_cycles == 0
    )
    entry_geometry_candidate = bool(
        contact_probe and stop_reason == f'ENTRY_{args.entry_stop_depth_mm}MM_GEOMETRY_HELD_10_STEPS'
        and [m['stage'] for m in milestones] ==
            ['high_xy','descend_120','descend_60','descend_25',entry_stage_name]
        # 终点按最后一次实际采样重新判定，不只信任已有的10周期里程碑。
        and final_ref_v_down_mm_s is not None and final_ref_z_error_mm is not None
        and entry_hold_ready(
            clearance_mm=final_clearance_mm, xy_error_mm=final_xy_error_mm,
            tilt_deg=final_tilt, actual_v_down_mm_s=final_measured_v_down_mm_s,
            reference_v_down_mm_s=final_ref_v_down_mm_s,
            reference_z_error_mm=final_ref_z_error_mm, limits=entry_limits)
        and clipped_cycles == 0 and contact_valid_samples > 0
        and peak_contact['net_force_N'] < entry_limits.max_force_N
        and peak_contact['bottom_force_N'] < entry_limits.max_bottom_force_N
    )
    trace_path = args.output.parent / 'preinsert_trace.csv'
    if trace:
        with trace_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(trace[0].keys()))
            writer.writeheader()
            writer.writerows(trace)
    result = {
        'status': (('PASS_PREINSERT_25_ONLY' if args.preinsert_stop_clearance_mm == 25
                    else f'PASS_DESCEND_{args.preinsert_stop_clearance_mm}_ONLY')
                   if profile_success else 'PASS_PREINSERT_ONLY' if success else 'NEEDS_PREINSERT_REVIEW'),
        'reason': stop_reason, 'experiment_type': 'staged_oracle_ik_preinsert_only',
        'uses_oracle_FOR_ENGINEERING_DIAGNOSTICS': True,
        'NOT_physical_insertion': True, 'NOT_policy_test': True,
        'NOT_contact_sensor_validation': True,
        'planned_clearances_mm': ([120.0, 60.0, 25.0, -2.0]
                                  if contact_probe else [120.0, 60.0, 25.0]),
        'diagnostic_stop_clearance_mm': args.preinsert_stop_clearance_mm,
        'strict_minimum_tip_clearance_mm': (-3.0 if contact_probe else 15.0),
        'stages_completed': milestones,
        'rgbd_visual_audit': rgbd_visual_audit if args.rgbd_nearhole else None,
        'control_steps_executed': k,
        'configured_episode_length_s': float(u.cfg.episode_length_s),
        'gravity_ff_mode': args.gravity_ff, 'gravity_ff_peak_command_nm': max_ff_nm,
        'gravity_ff_clipped_cycles': clipped_cycles,
        'final_tip_clearance_mm': final_clearance_mm,
        'final_tip_xy_error_mm': final_xy_error_mm,
        'final_tip_tilt_deg': final_tilt,
        'final_actual_v_down_mm_s': final_measured_v_down_mm_s,
        'final_reference_v_down_mm_s': final_ref_v_down_mm_s,
        'final_reference_z_error_mm': final_ref_z_error_mm,
        # 各阶段的通过记录来自连续10周期的阶段里程碑；最终目标另做实测复核。
        # 因此即便终点为25mm，也能确认120/60mm曾分别严格停稳。
        'strict_120mm_terminal_hold_met': ('descend_120' in [s['stage'] for s in milestones])
            if args.preinsert_guidance == 'profiled' else None,
        'strict_60mm_terminal_hold_met': ('descend_60' in [s['stage'] for s in milestones])
            if args.preinsert_guidance == 'profiled' else None,
        'strict_25mm_terminal_hold_met': ((
            'descend_25' in [s['stage'] for s in milestones])
            if contact_probe else (terminal_state_ok and
            'descend_25' in [s['stage'] for s in milestones]))
            if args.preinsert_guidance == 'profiled' and args.preinsert_stop_clearance_mm == 25 else None,
        'strict_target_terminal_hold_met': (entry_geometry_candidate if contact_probe else terminal_state_ok),
        'strict_120mm_hold_requirements': {
            'z_error_max_mm': 2.0, 'xy_error_max_mm': 1.0, 'tilt_max_deg': 2.0,
            'actual_abs_z_speed_max_mm_s': 0.5,
            'reference_abs_z_speed_max_mm_s': 0.5,
            'reference_z_error_max_mm': 0.5, 'continuous_control_cycles': 10,
        },
        'trace_csv': str(trace_path),
        'preinsert_guidance_mode': args.preinsert_guidance,
        'high_xy_profile_enabled': bool(args.high_xy_profile),
        'high_xy_profile_limits': ({'v_max_mm_s': 12.0, 'accel_mm_s2': 40.0,
                                    'reference_lead_max_mm': 2.0, 'braking_buffer_mm': 3.0}
                                   if args.high_xy_profile else None),
        'profiled_reference_limits': ({'max_speed_mm_s': 12.0,
                                       'max_accel_mm_s2': 40.0,
                                       'braking_buffer_mm': 5.0,
                                       'max_reference_lead_mm': 2.0,
                                       'actual_speed_guard_mm_s': 30.0}
                                      if args.preinsert_guidance == 'profiled' else None),
        'xy_realign_control_cycles': xy_realign_cycles,
        # FR3_OFFAXIS_RGBD_HOLDOUT_V1: 请求值只属于特权诊断元数据，不进入图像估计器。
        'offaxis_diagnostic_requested_xy_mm': (
            list(map(float, args.offaxis_eval_offset_mm)) if args.offaxis_eval_offset_mm is not None else None
        ),
        'offaxis_diagnostic_only': args.offaxis_eval_offset_mm is not None,
        'offaxis_not_policy_and_not_insertion_success': True,
        'goal_is_diagnostic_only': True,
        'safety_note': '只监测棒尖几何、关节速度与重力力矩；未验证全机器人碰撞/接触力。',
    }
    if contact_probe:
        # 绝不重用 PASS_PREINSERT 的标签：这不是学生策略或正式物理插入成功率。
        result.update({
            'status': (f'ENTRY_{args.entry_stop_depth_mm}MM_GEOMETRIC_CANDIDATE_NEEDS_PHYSICS_AUDIT'
                       if entry_geometry_candidate else 'CONTACT_PROBE_STOPPED_FOR_REVIEW'),
            'experiment_type':'fr3_attached_peg_oracle_contact_entry_diagnostic',
            'entry_stage_sequence':[entry_stage_name],
            'entry_depth_crossings':depth_crossings,
            'strict_20mm_hold_met':(entry_geometry_candidate if args.entry_stop_depth_mm == 20 else None),
            'NOT_physical_insertion':True,
            'NOT_contact_sensor_validation':True,
            'contact_sensor_positive_control_validated':False,
            'contact_sensor_valid_samples':contact_valid_samples,
            'contact_sensor_prim_path':LINK8_PATH,
            'contact_filtered_paths':[WALL_PATH, HOLE_PATH+'/BottomPlate'],
            'contact_force_definition':'Isaac Lab 2.3.1 ContactSensor normal force; 16 history samples, actual sampling cadence not yet validated',
            'contact_peak_N':peak_contact,
            'entry_target_depth_mm':entry_limits.target_depth_mm,
            'entry_max_depth_guard_mm':entry_limits.maximum_depth_mm,
            'entry_low_speed_reference_mm_s':4.0,
            'entry_speed_abort_mm_s':entry_limits.max_down_speed_mm_s,
            'entry_force_abort_N':entry_limits.max_force_N,
            'entry_bottom_abort_N':entry_limits.max_bottom_force_N,
            'entry_geometry_candidate':entry_geometry_candidate,
            'contact_positive_event_observed':peak_contact['net_force_N'] >= 0.1,
            'physics_audit_required':True,
            'safety_note':('接触传感器有效取样但0N不是正向标定；需要独立验证FR3安装棒的'
                           '正向接触响应和穿透情况，不能据几何到位认定物理有效插入。'),
        })
    return result


def run_wall_contact_positive_control(u, env, action, entry_report):
    """从验证过的 2mm 几何入口开始，单独做 FR3 安装棒的低速侧壁接触正向对照。

    不扩大既有插入深度、不修改旧的入口探针和 IK 参数。通过附加的独立 CSV
    记录横向位移与接触力。成功必须是**同一次试验**中净力和孔壁过滤力同时阳性。
    横向目标最多离孔中心 1.9mm；20/23mm 名义径向间隙为1.5mm。
    这个故意触壁实验仅用于确认碰撞/传感器，不能算作正式插孔成功率。
    """
    import csv
    from fr3_sim.ik_math import tip_jacobian_from_com
    from fr3_sim.control.ik import position_first_ik_step
    from fr3_sim.control.contact_wall_positive import (
        WallPositiveLimits, next_reference_offset_mm, wall_probe_guard, wall_force_evidence
    )

    limits = WallPositiveLimits()
    result = {
        'experiment_type': 'fr3_attached_peg_wall_positive_control_oracle_only',
        'status': 'WALL_PROBE_NOT_RUN', 'reason': None,
        'contact_sensor_positive_control_validated': False,
        'nominal_radial_clearance_mm': 1.5,
        'intentional_wall_touch': True,
        'planned_target_offset_mm': limits.target_offset_mm,
        'maximum_reference_step_mm_per_control_cycle': limits.max_reference_step_mm,
        'maximum_reference_lead_mm': limits.max_reference_lead_mm,
        'positive_contact_threshold_N': limits.force_positive_N,
        'force_abort_N': limits.force_abort_N,
        'trace_csv': str(args.output.parent / 'wall_positive_trace.csv'),
        'cycles': 0, 'sensor_samples': 0,
        'peak_force_N': {'net_force_N': 0.0, 'wall_force_N': 0.0, 'bottom_force_N': 0.0},
        'final_actual_offset_mm': None, 'final_tip_depth_mm': None,
        'last_force_sample': None,
        'NOT_final_physical_insertion_success': True,
        'NOT_policy_test': True,
    }
    if entry_report['status'] != 'ENTRY_2MM_GEOMETRIC_CANDIDATE_NEEDS_PHYSICS_AUDIT':
        result['status'] = 'WALL_PROBE_SKIPPED_ENTRY_NOT_VERIFIED'
        result['reason'] = '必须先通过原有2mm几何入口判据，不能绕过前序阶段'
        return result
    used_steps = int(entry_report['control_steps_executed'])
    remaining = min(limits.max_cycles, args.steps - used_steps)
    if remaining < 60:
        result['status'] = 'WALL_PROBE_SKIPPED_INSUFFICIENT_STEPS'
        result['reason'] = '剩余控制周期不足60，需重新运行并提高 --steps，而非绕开 episode 超时'
        return result

    hole = np.asarray(u.episode_truth['hole_center_world_m'], dtype=float)
    ref_offset_mm = 0.0
    prev_xy = None
    prev_z = None
    body_id = int(u.link8_ids[0])
    arm_ids = list(map(int, u.arm_ids))
    body_count = len(u.robot.data.body_names)
    records = []
    last_moving_offset_mm = None
    stuck_cycles = 0
    status = 'WALL_PROBE_MAX_STEPS_NO_POSITIVE_EVENT'
    # 不是无限回合：复用既有 episode 生命周期，多步控制只在原始预算内执行。
    for i in range(1, remaining + 1):
        pose = u.measure_peg_tip_oracle()
        tip = np.asarray(pose['tip_world_xyz_m'], dtype=float)
        axis = np.asarray(pose['peg_axis_world_xyz'], dtype=float)
        depth_mm = float((hole[2] - tip[2]) * 1000.)
        signed_x_offset_mm = float((tip[0] - hole[0]) * 1000.)
        radial_mm = float(np.linalg.norm(tip[:2] - hole[:2]) * 1000.)
        lateral_speed = (0.0 if prev_xy is None else
                         float(np.linalg.norm(tip[:2] - prev_xy) * 1000. / CTRL_DT))
        z_speed = (0.0 if prev_z is None else float((prev_z - tip[2]) * 1000. / CTRL_DT))
        prev_xy, prev_z = tip[:2].copy(), float(tip[2])
        tilt = float(pose['tilt_from_world_down_deg'])
        q = u.robot.data.joint_pos[0, u.arm_ids].detach().cpu().numpy().astype(float)
        dq = u.robot.data.joint_vel[0, u.arm_ids].detach().cpu().numpy().astype(float)
        speed = float(np.max(np.abs(dq)))
        sample = u.sample_peg_contact_forces()
        result['sensor_samples'] += 1
        result['last_force_sample'] = sample
        for key in result['peak_force_N']:
            result['peak_force_N'][key] = max(result['peak_force_N'][key], sample[key])
        records.append({
            'step': used_steps + i, 'control_cycle': i,
            'depth_mm': depth_mm, 'actual_x_offset_mm': signed_x_offset_mm,
            'actual_radial_mm': radial_mm, 'reference_x_offset_mm': ref_offset_mm,
            'lateral_speed_mm_s': lateral_speed, 'z_speed_mm_s': z_speed,
            'tilt_deg': tilt, 'max_joint_speed_rad_s': speed,
            'wall_force_N': sample['wall_force_N'],
            'net_force_N': sample['net_force_N'],
            'bottom_force_N': sample['bottom_force_N'],
        })
        reason = wall_probe_guard(
            depth_mm=depth_mm, actual_offset_mm=radial_mm,
            lateral_speed_mm_s=lateral_speed, z_speed_mm_s=z_speed,
            tilt_deg=tilt, joint_speed_rad_s=speed,
            net_force_N=sample['net_force_N'], wall_force_N=sample['wall_force_N'],
            bottom_force_N=sample['bottom_force_N'], limits=limits,
        )
        if reason is None:
            reason = wall_force_evidence(net_force_N=sample['net_force_N'],
                                         wall_force_N=sample['wall_force_N'], limits=limits)
        if reason is not None:
            status = reason
            break
        if signed_x_offset_mm >= 1.35:
            # 机械臂接近孔壁且位移不再进展时不允许无限增加关节参考。
            if last_moving_offset_mm is None or signed_x_offset_mm > last_moving_offset_mm + 0.02:
                last_moving_offset_mm = signed_x_offset_mm
                stuck_cycles = 0
            else:
                stuck_cycles += 1
            if stuck_cycles >= 25:
                status = 'WALL_PROBE_MOTION_STALL_WITHOUT_FORCE'
                break
        if radial_mm >= limits.target_offset_mm:
            # 几何上已超过 1.5mm 的名义间隙，但报告仍持续为0，不能宣称接触已验证。
            status = 'WALL_PROBE_GEOMETRIC_INTERFERENCE_WITHOUT_CONTACT_FORCE'
            break

        ref_offset_mm = next_reference_offset_mm(ref_offset_mm, signed_x_offset_mm, limits)
        goal = np.array([hole[0] + ref_offset_mm / 1000.0,
                         hole[1], hole[2] - 0.002], dtype=float)
        jac_raw = u.robot.root_physx_view.get_jacobians()
        jac = jac_raw.detach().cpu().numpy() if isinstance(jac_raw, torch.Tensor) else np.asarray(jac_raw)
        if jac.ndim != 4 or jac.shape[0] != 1 or jac.shape[2] != 6 or jac.shape[3] != u.robot.num_joints:
            raise RuntimeError(f'孔壁正向对照：Jacobian维度不符合预期 {jac.shape}')
        if jac.shape[1] == body_count-1:
            jac_id = body_id-1
        elif jac.shape[1] == body_count:
            jac_id = body_id
        else:
            raise RuntimeError('孔壁正向对照：无法确定link8的Jacobian索引')
        com = u.robot.data.body_com_pos_w[0,body_id].detach().cpu().numpy().astype(float)
        jac_tip = tip_jacobian_from_com(jac[0,jac_id][:,arm_ids].astype(float), tip, com)
        joint_limits = u.robot.data.soft_joint_pos_limits[0,u.arm_ids].detach().cpu().numpy().astype(float)
        q_ref, _ = position_first_ik_step(
            jac_tip, tip, axis, goal, q, joint_limits,
            max_cartesian_step_m=0.00015, max_joint_step_rad=0.001)
        u._ik_ref[0,u.arm_ids] = torch.as_tensor(q_ref, device=u.device, dtype=u._ik_ref.dtype)
        _, _, terminated, truncated, _ = env.step(action)
        if bool(terminated.any().item()) or bool(truncated.any().item()):
            status = 'WALL_PROBE_UNEXPECTED_ENV_RESET'
            break
        if not u._gravity_last['enabled'] or int(u._gravity_last['clip_count']) != 0:
            status = 'WALL_PROBE_GRAVITY_FF_INVALID'
            break
        # 运动后立即读取一次接触力；若本周期触发保护，不再下发新的运动指令。
        after = u.sample_peg_contact_forces()
        result['sensor_samples'] += 1
        result['last_force_sample'] = after
        for key in result['peak_force_N']:
            result['peak_force_N'][key] = max(result['peak_force_N'][key], after[key])
        after_guard = wall_probe_guard(
            depth_mm=depth_mm, actual_offset_mm=radial_mm,
            lateral_speed_mm_s=lateral_speed, z_speed_mm_s=z_speed,
            tilt_deg=tilt, joint_speed_rad_s=speed,
            net_force_N=after['net_force_N'], wall_force_N=after['wall_force_N'],
            bottom_force_N=after['bottom_force_N'], limits=limits,
        )
        after_reason = after_guard or wall_force_evidence(net_force_N=after['net_force_N'],
                                                          wall_force_N=after['wall_force_N'], limits=limits)
        if after_reason is not None:
            status = after_reason
            # 这行只记录接触力；真实运动后的位置在函数结束时再次测量。
            break

    final = u.measure_peg_tip_oracle()
    end_tip = np.asarray(final['tip_world_xyz_m'], dtype=float)
    result['cycles'] = len(records)
    result['status'] = status
    result['final_actual_offset_mm'] = float(np.linalg.norm(end_tip[:2]-hole[:2])*1000.)
    result['final_tip_depth_mm'] = float((hole[2]-end_tip[2])*1000.)
    result['contact_sensor_positive_control_validated'] = (status == 'POSITIVE_WALL_CONTACT_OBSERVED')
    result['reason'] = ('独立FR3附着棒侧壁正向对照；接触信号出现即结束，不继续加深插入。'
                        if result['contact_sensor_positive_control_validated'] else
                        '未通过正向对照；检查trace、过滤器、碰撞及关节阻滞，不得直接增加插入深度。')
    if records:
        with (args.output.parent / 'wall_positive_trace.csv').open('w',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    return result


def run_gravity_hold(u, env, action):
    """正常重力静态保持对照：保持同一初始参考角，不执行IK与任何插孔。

    记录前馈关闭和开启的真实棒尖Z漂移、最大关节误差与补偿力矩命令。
    此实验的PhysX计算前馈仅用于底层动力学诊断，不是正式学生的观测。
    """
    import csv
    start = u.measure_peg_tip_oracle()
    z0 = float(start['tip_world_xyz_m'][2])
    q0 = u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
    rows = []
    for k in range(1, args.steps + 1):
        _,_,terminated,truncated,_ = env.step(action)
        if bool(terminated.any().item()) or bool(truncated.any().item()):
            raise RuntimeError(f'gravity-hold: 第{k}周期发生自动终止/重置')
        pose = u.measure_peg_tip_oracle()
        z = float(pose['tip_world_xyz_m'][2])
        q = u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
        q_ref = u._ref[0,u.arm_ids].detach().cpu().numpy().astype(float)
        bias = u._bias[0,u.arm_ids].detach().cpu().numpy().astype(float)
        rows.append({
            'step':k,'time_s':k*CTRL_DT,
            'tip_z_m':z,'dz_from_initial_mm':(z-z0)*1000,
            'tip_x_m':pose['tip_world_xyz_m'][0],
            'tip_y_m':pose['tip_world_xyz_m'][1],
            'max_abs_joint_delta_from_initial_rad':float(np.max(np.abs(q-q0))),
            'max_abs_joint_reference_error_rad':float(np.max(np.abs(q_ref-q))),
            'max_abs_bias_rad':float(np.max(np.abs(bias))),
            'max_gravity_ff_command_nm':u._gravity_last['max_command_nm'],
            'gravity_ff_clip_count':u._gravity_last['clip_count'],
        })
        if z < geom.HOLE_BASE_WORLD[2] + 0.12:
            raise RuntimeError(f'gravity-hold: 棒尖下降到安全高度以下，第{k}周期停止')
    csv_path = args.output.parent/'gravity_hold_trace.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    z_drift = np.array([r['dz_from_initial_mm'] for r in rows],dtype=float)
    final = u.measure_peg_tip_oracle()
    return {
        'status':'GRAVITY_HOLD_DIAGNOSTIC_COMPLETE',
        'experiment_type':'static_hold_normal_gravity',
        'gravity_ff':args.gravity_ff,
        'gravity_vector_m_s2':[0,0,-9.81],
        'same_kp_kd_ki_as_baseline':True,
        'no_ik':True,'not_policy':True,'not_fr3_insertion':True,
        'physics_truth_for_diagnostics_only':True,
        'steps_executed':len(rows),
        'initial_tip_z_m':z0,'final_tip_z_m':float(final['tip_world_xyz_m'][2]),
        'final_z_drift_mm':float(z_drift[-1]),
        'max_abs_z_drift_mm':float(np.max(np.abs(z_drift))),
        'min_z_drift_mm':float(np.min(z_drift)),
        'first_cycle_z_drift_mm':rows[0]['dz_from_initial_mm'],
        'max_abs_joint_reference_error_rad':max(r['max_abs_joint_reference_error_rad'] for r in rows),
        'max_abs_bias_rad':max(r['max_abs_bias_rad'] for r in rows),
        'gravity_ff_clip_count_max':max(r['gravity_ff_clip_count'] for r in rows),
        'gravity_ff_max_command_nm':max(r['max_gravity_ff_command_nm'] for r in rows),
        'gravity_joint_order_verified':bool(u._gravity_last['joint_order_verified']),
        'trace_csv':str(csv_path),
        'interpretation_note':'静态保持结果不能单独证明IK动态跟踪，也不能直接当作正式策略重力补偿许可',
    }


def run():
    geom.validate_dimensions()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={
        'scene_version': VERSION,'status':'ERROR','seed':args.seed,
        'scenario':'FR3 + 20mm peg + continuous static triangle-mesh hole in Isaac Lab',
        'does_not_test_contact_response':True,
        'does_not_train_policy':True,
        'does_not_verify_multi_episode_reset':True,
        'physics_dt_s':SIM_DT,'control_dt_s':CTRL_DT,'requested_steps':args.steps,
        'fr3_usd':FR3_USD,
        'policy_observation_whitelist':'q7+dq7 (14 values); no peg/hole truth',
    }
    if args.mode != 'rgbd-smoke':
        report['oracle_truth'] = geom.sample_episode(args.seed)
    env=None
    try:
        name='FR3-PegHole-CleanScene'
        gym.register(id=name,entry_point=f'{__name__}:FR3PegHoleSceneEnv',disable_env_checker=True)
        cfg=FR3PegHoleSceneCfg()
        cfg.scene.num_envs=1
        cfg.seed=args.seed
        cfg.sim.device=args.device or 'cuda:0'
        cfg.sim.gravity=(0,0,-9.81)
        if args.mount_obs_q_file is not None:
            # 只读参考q(7)：这是先前oracle实验结束时的机器人本体状态，
            # 不是每轮真实棒安装偏差、孔中心，也不会传给颜色检测器。
            q_reference = json.loads(args.mount_obs_q_file.read_text(encoding='utf-8'))
            if (q_reference.get('stage') != 'descend_25'
                    or q_reference.get('arm_joint_names') != ARM_NAMES
                    or int(q_reference.get('seed',-1)) != int(args.seed)
                    or not q_reference.get('controller_used_oracle_to_reach_pose')):
                raise RuntimeError('MOUNT_OBS_REFERENCE_INVALID_OR_SEED_MISMATCH')
            qval = np.asarray(q_reference['arm_q_rad'], dtype=float)
            if qval.shape != (7,) or not np.isfinite(qval).all():
                raise RuntimeError('MOUNT_OBS_REFERENCE_JOINT_SHAPE_INVALID')
            for j,angle in zip(ARM_NAMES,qval):
                cfg.robot_cfg.init_state.joint_pos[j]=float(angle)
            # 只报告到诊断文件，不作为学生观测。
            report['mount_observability_diagnostic']={
                'same_reference_seed':int(args.seed),
                'mount_xy_override_mm':[float(v) for v in args.mount_obs_offset_mm],
                'reference_joint_file':str(args.mount_obs_q_file),
                'reference_joint_rad':qval.tolist(),
                'not_student_observation':True,
            }
        env=gym.make(name,cfg=cfg)
        u=env.unwrapped
        obs,_=env.reset(seed=args.seed)
        report['mode'] = args.mode
        report['joint_names']=list(u.robot.joint_names)
        report['link8_names']=list(u.link8_names)
        if args.mode != 'rgbd-smoke':
            report['scene_usd_checks']=u.usd_checks
            report['peg_tip_local_in_link8_m']=as_finite_list(u.tip_link_local_m)
            report['peg_axis_local_in_link8']=as_finite_list(u.axis_link_local)
        if tuple(obs['policy'].shape)!=(1,14):
            raise RuntimeError(f'策略观测泄漏或shape错误：{list(obs["policy"].shape)}')
        # 把启动前的 USD 场景导出以核查孔壁、棒和机械臂实例（不是动画录像）。
        stage=omni.usd.get_context().get_stage()
        if args.mode != 'rgbd-smoke':
            usd_export=args.output.with_suffix('.usda')
            if not stage.GetRootLayer().Export(str(usd_export)):
                raise RuntimeError('USD场景导出失败，检查输出挂载')
            report['scene_usda']=str(usd_export)
            print('[FR3_SCENE_SCENE] '+str(usd_export),flush=True)
        # GUI 中将视点对准工作区域。set_camera_view 不改变用于控制的场景几何。
        if not args.headless:
            try:
                sim_utils.set_camera_view(eye=(1.1, 0.80, 0.92), target=(0.35, 0., 0.37))
            except Exception as exc:
                print('[VIEW_CAMERA_WARNING] '+str(exc),flush=True)
        action=torch.zeros((1,7),device=u.device,dtype=torch.float32)
        if args.mode == 'rgbd-smoke' or args.rgbd_nearhole:
            u.configure_fixed_rgbd_views()
            report['wrist_camera_mount'] = u.wrist_camera_mount
            if args.rgbd_nearhole:
                # 记录视觉诊断开始时的帧号；两个采样阶段都必须确认相机帧持续更新。
                u._rgbd_initial_frame_counter = {
                    name: int(camera.frame[0].item())
                    for name, camera in u.rgbd_cameras.items()
                }
                u._rgbd_last_capture_frame = {}
        if args.mode == 'rgbd-smoke':
            # 只在本模式读取光学传感器。读取的是渲染图片和本体关节状态；
            # 不调用 measure_peg_tip_oracle()，也不落盘随机 hole/mount 真值。
            # 每次控制步实际读取 RGB-D 数据，迫使延迟传感器缓冲更新。
            # 原冒烟只在末尾读取一次，frame_counter=1不是相机坏掉的证据。
            frame_history = {name: [] for name in RGBD_CAMERA_NAMES}
            for k in range(1, args.steps + 1):
                _o, _r, terminated, truncated, _info = env.step(action)
                if bool(terminated.any().item()) or bool(truncated.any().item()):
                    raise RuntimeError(f'RGBD_SMOKE_ENV_RESET_AT_STEP_{k}')
                u.get_rgbd_sensor_observation()
                for name, camera in u.rgbd_cameras.items():
                    frame_history[name].append(int(camera.frame[0].item()))
            sensor_obs = u.get_rgbd_sensor_observation()
            report['sensor_observation_keys'] = sorted(sensor_obs)
            report['proprio_shape'] = list(sensor_obs['proprio_q_dq'].shape)
            report['proprio_q_arm_rad'] = as_finite_list(sensor_obs['proprio_q_dq'][0,:7].detach().cpu().numpy())
            if tuple(sensor_obs['proprio_q_dq'].shape) != (1, 14):
                raise RuntimeError('RGBD_SMOKE_PROPRIO_SHAPE_INVALID')
            report['cameras'] = {}
            all_good = True
            for name in RGBD_CAMERA_NAMES:
                rgb = sensor_obs[f'{name}_rgb'][0].detach().cpu().numpy().copy()
                dep = sensor_obs[f'{name}_depth_m'][0].detach().cpu().numpy().copy()
                health = inspect_rgbd_frame(rgb, dep)
                frame_idx = int(u.rgbd_cameras[name].frame[0].item())
                health['camera_frame_counter'] = frame_idx
                health['frame_counter_history'] = frame_history[name]
                health['frame_counter_advances'] = len(set(frame_history[name])) > 1
                # 实际位姿用于跨seed权限审计，属于固定标定与本体运动的合法相机量；
                # 不读取真实孔位，也不将 oracle 物体状态拼入学生接口。
                health['measured_camera_pos_w_m'] = as_finite_list(
                    u.rgbd_cameras[name].data.pos_w[0].detach().cpu().numpy())
                health['measured_camera_quat_wxyz'] = as_finite_list(
                    u.rgbd_cameras[name].data.quat_w_world[0].detach().cpu().numpy())
                # 相机内参和固定标定点本身是可公开的传感器配置；它们不是随机孔真值。
                intrinsic_k = u.rgbd_cameras[name].data.intrinsic_matrices[0].detach().cpu().numpy()
                if intrinsic_k.shape != (3, 3) or not np.isfinite(intrinsic_k).all():
                    raise RuntimeError(f'{name}: CAMERA_INTRINSIC_INVALID')
                health['intrinsics_3x3_px'] = as_finite_list(intrinsic_k)
                if name == 'wrist':
                    health['configured_link8_local_pos_m'] = list(u.wrist_camera_mount['local_pos_m'])
                    health['configured_link8_local_rot_wxyz'] = list(u.wrist_camera_mount['local_rot_wxyz'])
                    health['wrist_mount_preset'] = u.wrist_camera_mount['preset']
                    health['wrist_mount_source'] = u.wrist_camera_mount['source']
                    health['sensor_parent'] = LINK8_PATH
                    health['pose_source'] = 'rigid_link8_fixed_offset_not_peg_mount'
                else:
                    health['configured_eye_world_m'] = list(RGBD_RIG[name][0])
                    health['configured_look_at_world_m'] = list(RGBD_RIG[name][1])
                    health['sensor_parent'] = f'{ENV_ROOT}/Sensors'
                    health['pose_source'] = 'fixed_workspace_calibration_not_oracle'
                health['calibration_status'] = 'configured_not_extrinsic_accuracy_verified'
                if not health['frame_counter_advances']:
                    health['healthy'] = False
                    health['issues'].append('CAMERA_FRAME_COUNTER_NOT_ADVANCING')
                images = save_rgbd_frame(args.output.parent, name, rgb, dep)
                health['files'] = images
                report['cameras'][name] = health
                all_good = all_good and bool(health['healthy'])
            # 判别干预后的关节姿态是否仍与25mm参考姿态一致：不同场景
            # 必须由离线脚本进一步横向比较，不能只凭图像差异认为来自棒。
            if args.mount_obs_q_file is not None:
                actual_q = u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().astype(float)
                qerr = float(np.max(np.abs(actual_q-qval)))
                report['mount_observability_diagnostic'].update({
                    'actual_joint_rad':actual_q.tolist(),
                    'max_joint_error_from_reference_rad':qerr,
                    'has_positional_pose_drift':qerr > 0.002,
                    'uses_gravity_ff_diagnostic':args.gravity_ff=='on',
                })
                if qerr > 0.002:
                    all_good=False
                    report['mount_observability_diagnostic']['status']='REFERENCE_POSE_DRIFT_REVIEW'
                else:
                    report['mount_observability_diagnostic']['status']='POSE_REPLAY_WITHIN_TOLERANCE'
            report['contains_oracle_truth'] = args.mount_obs_q_file is not None
            # FR3_ABSOLUTE_TRUTH_AUDIT_V1：RGB-D 已保存后，另行采集 oracle 真值。
            # 只能存在于运行后的离线审计，不进入 sensor_obs / 估计器 / 策略。
            if args.diagnostic_truth_sidecar:
                # 同一个 env.step 结束状态：采样相机视觉之后没有推进任何物理步。
                # 直接读取运行时 PhysX link8 刚体状态，组合真实安装变换计算棒尖。
                peg_truth = u.measure_peg_tip_oracle()
                c_data = u.rgbd_cameras['wrist'].data
                cam_pos = np.asarray(c_data.pos_w[0].detach().cpu(), dtype=float)
                # Isaac Lab 2.3.1：quat_w_ros 为 (w,x,y,z)，光学坐标 x右/y下/z前。
                cam_quat_ros = np.asarray(c_data.quat_w_ros[0].detach().cpu(), dtype=float)
                cam_rot_ros = quat_wxyz_to_rot(cam_quat_ros)
                tip_world = np.asarray(peg_truth['tip_world_xyz_m'], dtype=float)
                peg_axis_world = np.asarray(peg_truth['peg_axis_world_xyz'], dtype=float)
                link_pos_world = np.asarray(peg_truth['link8_world_xyz_m'], dtype=float)
                link_rot_world = quat_wxyz_to_rot(peg_truth['link8_world_quat_wxyz'])
                cam_pos_from_link8 = link_pos_world + link_rot_world @ np.asarray(
                    u.wrist_camera_mount['local_pos_m'], dtype=float)
                hole_world = np.asarray(u.episode_truth['hole_center_world_m'], dtype=float)
                hole_axis_world = np.array([0., 0., -1.], dtype=float)
                to_optical = lambda p: (cam_rot_ros.T @ (np.asarray(p) - cam_pos)).tolist()
                sidecar = {
                    'format': 'FR3_ABSOLUTE_TRUTH_AUDIT_V1',
                    'diagnostic_only': True,
                    'never_student_observation': True,
                    'seed': int(args.seed),
                    'mount_xy_override_mm': [float(v) for v in args.mount_obs_offset_mm],
                    'wrist_preset': args.wrist_view_preset,
                    'camera_frame_counter': int(u.rgbd_cameras['wrist'].frame[0].item()),
                    'camera_pos_world_m': cam_pos.tolist(),
                    'camera_quat_w_ros_wxyz': cam_quat_ros.tolist(),
                    'camera_pos_from_link8_mount_world_m': cam_pos_from_link8.tolist(),
                    'camera_sensor_vs_mount_pos_error_mm': float(np.linalg.norm(
                        cam_pos_from_link8-cam_pos)*1000.),
                    'link8_world_xyz_m': link_pos_world.tolist(),
                    'link8_world_quat_wxyz': peg_truth['link8_world_quat_wxyz'],
                    'peg_tip_world_m': tip_world.tolist(),
                    'peg_axis_toward_hole_world_unit': peg_axis_world.tolist(),
                    'hole_opening_center_world_m': hole_world.tolist(),
                    'hole_axis_toward_inside_world_unit': hole_axis_world.tolist(),
                    'peg_tip_optical_m': to_optical(tip_world),
                    'peg_axis_toward_hole_optical_unit': (cam_rot_ros.T @ peg_axis_world).tolist(),
                    'hole_opening_center_optical_m': to_optical(hole_world),
                    'hole_axis_toward_inside_optical_unit': (cam_rot_ros.T @ hole_axis_world).tolist(),
                    'source': 'runtime_PhysX_link8_plus_episode_USD_mount_and_fixed_hole_geometry',
                    'camera_optical_source': 'isaaclab_2_3_1_quat_w_ros',
                }
                # 真值与 RGB-D 文件不在同一目录，未来不得递归搜集这一路径作为训练样本。
                private_dir = args.output.parent.parent / '_privileged_truth_only'
                private_dir.mkdir(parents=True, exist_ok=True)
                private_file = private_dir / (args.output.parent.name + '.json')
                private_file.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding='utf-8')
                print('[FR3_ABSOLUTE_PRIVATE_TRUTH] ' + str(private_file), flush=True)
                # FR3_POSE_SOURCE_PROBE_V1: 独立的多来源相机位姿对照，仅诊断侧文件。
                # 此代码位于 diagnostic_truth_sidecar 分支，不进入观测和在线控制。
                pose_probe = {
                    'audit': 'FR3_POSE_SOURCE_PROBE_V1',
                    'diagnostic_only': True,
                    'never_student_observation': True,
                    'camera_prim_path': f'{LINK8_PATH}/WristCamera',
                    'frame_number': int(u.rgbd_cameras['wrist'].frame[0].item()),
                    'source_scene_script': str(__file__),
                }
                cam_obj = u.rgbd_cameras['wrist']
                pose_probe['config_update_latest_camera_pose'] = bool(
                    getattr(cam_obj.cfg, 'update_latest_camera_pose', False))
                pose_probe['camera_data_pos_w_m'] = cam_pos.tolist()
                pose_probe['physx_link8_world_pos_m'] = link_pos_world.tolist()
                pose_probe['physx_link8_plus_nominal_mount_camera_pos_m'] = cam_pos_from_link8.tolist()
                pose_probe['camera_data_vs_physx_mount_mm'] = float(
                    np.linalg.norm(cam_pos - cam_pos_from_link8)*1000.0)

                # USD XformCache 可能是缓存/初始场景：仅对照，不强行把它当真值。
                for source_name, prim_path in (
                    ('usd_camera', f'{LINK8_PATH}/WristCamera'),
                    ('usd_link8', LINK8_PATH),
                ):
                    try:
                        probe_prim = stage.GetPrimAtPath(prim_path)
                        if not probe_prim.IsValid():
                            raise RuntimeError('USD_PRIM_MISSING')
                        mat = UsdGeom.XformCache(
                            Usd.TimeCode.Default()).GetLocalToWorldTransform(probe_prim)
                        xyz = mat.ExtractTranslation()
                        pose_probe[f'{source_name}_world_pos_m'] = [float(v) for v in xyz]
                    except Exception as pose_exc:
                        pose_probe[f'{source_name}_error'] = (
                            f'{type(pose_exc).__name__}: {pose_exc}')

                # 另一个 API 视角，若版本不支持则只记录错误，不使 RGB-D 诊断崩溃。
                try:
                    pos_now, quat_now = cam_obj.get_world_poses(convention='ros')
                    pose_probe['camera_get_world_poses_pos_m'] = as_finite_list(pos_now[0])
                    pose_probe['camera_get_world_poses_quat_ros_wxyz'] = as_finite_list(quat_now[0])
                except Exception as pose_exc:
                    pose_probe['camera_get_world_poses_error'] = (
                        f'{type(pose_exc).__name__}: {pose_exc}')

                # FR3_FABRIC_POSE_READ_PROBE_V1: 与同一帧 RGB-D 对照的只读 Fabric 查询。
                # 注意 get_world_poses(usd=False) 不等于 Camera.data.pos_w，也不修改物体位置。
                # 结果只写入 _pose_probe_private_only 私有诊断目录，绝不流入观测或策略。
                pose_probe['fabric_query_object_type'] = (
                    type(getattr(cam_obj, '_view', None)).__module__ + '.' +
                    type(getattr(cam_obj, '_view', None)).__name__)
                try:
                    camera_view = getattr(cam_obj, '_view', None)
                    if camera_view is None or not hasattr(camera_view, 'get_world_poses'):
                        raise RuntimeError('CAMERA_INTERNAL_VIEW_NOT_AVAILABLE')
                    # Isaac Sim 5.1 传统 XFormPrim API: usd=False 直接读 Fabric。
                    p_fabric, q_fabric = camera_view.get_world_poses(usd=False)
                    p_fabric = np.asarray(
                        p_fabric.detach().cpu().numpy() if hasattr(p_fabric, 'detach')
                        else p_fabric.numpy() if hasattr(p_fabric, 'numpy') else p_fabric,
                        dtype=float).reshape(-1, 3)[0]
                    q_fabric = np.asarray(
                        q_fabric.detach().cpu().numpy() if hasattr(q_fabric, 'detach')
                        else q_fabric.numpy() if hasattr(q_fabric, 'numpy') else q_fabric,
                        dtype=float).reshape(-1, 4)[0]
                    pose_probe['fabric_wrist_camera_pos_w_m'] = p_fabric.tolist()
                    pose_probe['fabric_wrist_camera_quat_world_wxyz'] = q_fabric.tolist()
                    pose_probe['fabric_vs_physx_mount_mm'] = float(
                        np.linalg.norm(p_fabric - cam_pos_from_link8)*1000.0)
                    pose_probe['fabric_vs_usd_camera_mm'] = float(
                        np.linalg.norm(p_fabric - np.asarray(
                            pose_probe['usd_camera_world_pos_m']))*1000.0)
                except Exception as exc:
                    pose_probe['fabric_camera_query_error'] = (
                        f'{type(exc).__name__}: {exc}')
                # 同一 _view 通过 USD 查询：检查它是否像 XformCache 一样仍停在初始位置。
                try:
                    camera_view = getattr(cam_obj, '_view', None)
                    if camera_view is None or not hasattr(camera_view, 'get_world_poses'):
                        raise RuntimeError('CAMERA_INTERNAL_VIEW_NOT_AVAILABLE')
                    p_usd, _ = camera_view.get_world_poses(usd=True)
                    p_usd = np.asarray(
                        p_usd.detach().cpu().numpy() if hasattr(p_usd, 'detach')
                        else p_usd.numpy() if hasattr(p_usd, 'numpy') else p_usd,
                        dtype=float).reshape(-1, 3)[0]
                    pose_probe['view_usd_wrist_camera_pos_w_m'] = p_usd.tolist()
                except Exception as exc:
                    pose_probe['view_usd_camera_query_error'] = (
                        f'{type(exc).__name__}: {exc}')
                probe_file = (args.output.parent.parent / '_pose_probe_private_only'
                              / (args.output.parent.name + '.json'))
                probe_file.parent.mkdir(parents=True, exist_ok=True)
                probe_file.write_text(json.dumps(pose_probe, ensure_ascii=False,
                                                 indent=2), encoding='utf-8')
                print('[FR3_POSE_SOURCE_PROBE] ' + json.dumps({
                    'config_update_latest_camera_pose': pose_probe['config_update_latest_camera_pose'],
                    'camera_data_vs_physx_mount_mm': round(
                        pose_probe['camera_data_vs_physx_mount_mm'], 3),
                    'output': str(probe_file),
                }, ensure_ascii=False), flush=True)
            report['does_not_train_policy'] = True
            report['status'] = 'RGBD_SENSOR_SMOKE_PASS' if all_good else 'RGBD_SENSOR_SMOKE_NEEDS_REVIEW'
            print('[FR3_RGBD_SMOKE_RESULT] ' + json.dumps({
                'status': report['status'],
                'seed': args.seed,
                'camera_health': {key: {'healthy': value['healthy'],
                                         'rgb_std': value['rgb_std'],
                                         'depth_valid_fraction': value['depth_valid_fraction'],
                                         'depth_spread_m': value['depth_spread_m'],
                                         'issues': value['issues']}
                                  for key, value in report['cameras'].items()},
                'sensor_observation_keys': report['sensor_observation_keys'],
                'contains_oracle_truth': bool(args.mount_obs_q_file is not None),
                'mount_observability_diagnostic': report.get('mount_observability_diagnostic'),
                'does_not_train_policy': True,
            }, ensure_ascii=False), flush=True)
            return 0 if all_good else 1
        start=u.measure_peg_tip_oracle()
        report['physics_initial']=start
        reports=[]
        if args.mode == 'gravity-hold':
            result = run_gravity_hold(u, env, action)
            report.update(result)
            print('[FR3_GRAVITY_HOLD_SUMMARY] '+json.dumps({
                'status':report['status'],'gravity_ff':args.gravity_ff,
                'first_cycle_z_drift_mm':report['first_cycle_z_drift_mm'],
                'max_abs_z_drift_mm':report['max_abs_z_drift_mm'],
                'final_z_drift_mm':report['final_z_drift_mm'],
                'gravity_ff_clip_count_max':report['gravity_ff_clip_count_max']},
                ensure_ascii=False),flush=True)
            return 0
        if args.mode in ('ik-preinsert', 'ik-contact-probe'):
            result = run_ik_preinsert_staged(u, env, action)
            report.update(result)
            if args.wall_positive_control:
                report['entry_probe_status_before_positive'] = result['status']
                report['entry_probe_reason_before_positive'] = result['reason']
                # 这是额外、显式选择的独立正向接触测试，不改变原入口探针的判定。
                # 单独记载为 positive_control，不把有意碰壁的阶段计入插入成功率。
                positive = run_wall_contact_positive_control(u, env, action, result)
                report['positive_control'] = positive
                report['status'] = positive['status']
                report['reason'] = positive['reason']
                report['contact_sensor_positive_control_validated'] = positive['contact_sensor_positive_control_validated']
                print('[FR3_WALL_POSITIVE_SUMMARY] '+json.dumps({
                    'status':positive['status'],
                    'validated':positive['contact_sensor_positive_control_validated'],
                    'peak_force_N':positive['peak_force_N'],
                    'final_actual_offset_mm':positive['final_actual_offset_mm'],
                    'final_tip_depth_mm':positive['final_tip_depth_mm'],
                    'cycles':positive['cycles'],
                },ensure_ascii=False),flush=True)
            print(('[FR3_CONTACT_ENTRY_SUMMARY]' if args.mode == 'ik-contact-probe'
                   else '[FR3_PREINSERT_SUMMARY]') + ' ' + json.dumps({
                'status': report['status'], 'reason': report['reason'],
                'stages_completed': [m['stage'] for m in report['stages_completed']],
                'final_tip_clearance_mm': report['final_tip_clearance_mm'],
                'final_tip_xy_error_mm': report['final_tip_xy_error_mm'],
                'final_tip_tilt_deg': report['final_tip_tilt_deg'],
                'gravity_ff_peak_command_nm': report['gravity_ff_peak_command_nm'],
                'contact_peak_N':report.get('contact_peak_N'),
            }, ensure_ascii=False), flush=True)
            return 0 if report['status'] in ('PASS_DESCEND_120_ONLY', 'PASS_DESCEND_60_ONLY',
                'PASS_PREINSERT_25_ONLY', 'PASS_PREINSERT_ONLY',
                'ENTRY_2MM_GEOMETRIC_CANDIDATE_NEEDS_PHYSICS_AUDIT',
                'ENTRY_20MM_GEOMETRIC_CANDIDATE_NEEDS_PHYSICS_AUDIT',
                'POSITIVE_WALL_CONTACT_OBSERVED') else 1
        if args.mode == 'ik-xy':
            # 新分支与此前失败的ik-smoke隔离，不覆盖原始诊断结果。
            result=run_ik_xy_only(u,env,action)
            report.update(result)
            print('[FR3_IK_XY_SUMMARY] '+json.dumps({
                'status':report['status'],'reason':report['reason'],
                'final_tip_xy_error_mm':report['final_tip_xy_error_mm'],
                'final_tip_height_error_mm':report['final_tip_height_error_mm'],
                'final_tilt_deg':report['final_tilt_deg'],
                'steps_executed':report['steps_executed'],
            },ensure_ascii=False),flush=True)
            return 0 if report['status']=='PASS_IK_XY_ONLY' else 1
        if args.mode == 'ik-smoke':
            # 这不是正式策略：从场景生成真值取得孔中心，仅供验证 FR3 IK 和控制链。
            from fr3_sim.ik_math import tip_jacobian_from_com, dls_step  # 不在 policy 中使用
            result = run_ik_preinsert(u, env, action, report, tip_jacobian_from_com, dls_step)
            report.update(result)
            print('[FR3_IK_SUMMARY] '+json.dumps({
                'status':report['status'],
                'final_tip_distance_mm':report.get('final_tip_distance_mm'),
                'final_tilt_deg':report.get('final_tilt_deg'),
                'steps_executed':report.get('steps_executed'),
                'reason':report.get('reason'),
            }, ensure_ascii=False), flush=True)
            return 0 if report['status']=='PASS_IK_PREINSERT_ONLY' else 1
        if args.mode == 'preview':
            # 预览模式只验证场景装配。等待用户关闭 Isaac 窗口；不自动下插。
            report['checks']={
                'smooth_static_hole_wall':u.usd_checks['wall_segment_count']==1 and u.usd_checks['wall_collision_approximation']=='none',
                'peg_collider_enabled':u.usd_checks['peg_collider_enabled'],
                'hole_colliders_enabled':u.usd_checks['all_wall_colliders_enabled'],
                'peg_not_independent_body':u.usd_checks['peg_rigidbody_absent'],
                'policy_observation_1x14':tuple(obs['policy'].shape)==(1,14),
            }
            report['status']='PREVIEW_READY' if all(report['checks'].values()) else 'FAIL_SCENE_ASSEMBLY'
            # 先落盘，以免用户直接退出界面导致日志丢失。
            args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print('[PREVIEW_READY] USD='+str(usd_export)+'; seed='+str(args.seed)
                  +'; 随机扰动详见报告；本模式不自动插孔；关闭窗口结束。',flush=True)
            if report['status']!='PREVIEW_READY':
                return 1
            try:
                while simulation_app.is_running():
                    env.step(action)  # 维持安全关节位置指令并让渲染器刷新
            except KeyboardInterrupt:
                pass
            report['status']='PREVIEW_FINISHED'
            return 0
        q_history=[]
        for k in range(1,args.steps+1):
            obs,reward,terminated,truncated,_=env.step(action)
            if bool(terminated.any().item()) or bool(truncated.any().item()):
                raise RuntimeError(f'第{k}步意外终止，检查不良物理状态或时间限制')
            if tuple(obs['policy'].shape)!=(1,14) or not bool(torch.isfinite(obs['policy']).all().item()):
                raise RuntimeError(f'第{k}步策略观测异常')
            q_history.append(u.robot.data.joint_pos[0,u.arm_ids].detach().cpu().numpy().copy())
            if k in (1,10,40,80,90,100,args.steps):
                reports.append({'step':k,
                                'j1_reference_rad':float(u._ref[0,u.arm_ids[0]].item()),
                                'j1_actual_rad':float(u.robot.data.joint_pos[0,u.arm_ids[0]].item()),
                                'peg_oracle':u.measure_peg_tip_oracle()})
        final=u.measure_peg_tip_oracle()
        report['physics_final']=final
        report['selected_samples']=reports
        motion=float(np.linalg.norm((np.array(final['tip_world_xyz_m'])-
                                      np.array(start['tip_world_xyz_m'])))*1000)
        report['observed_tip_displacement_mm']=motion
        report['checks']={
            'smooth_static_hole_wall':u.usd_checks['wall_segment_count']==1 and u.usd_checks['wall_collision_approximation']=='none',
            'peg_collider_enabled':u.usd_checks['peg_collider_enabled'],
            'hole_colliders_enabled':u.usd_checks['all_wall_colliders_enabled'],
            'no_independent_peg_rigid_body':u.usd_checks['peg_rigidbody_absent'],
            'policy_observation_shape_1x14':tuple(obs['policy'].shape)==(1,14),
            'fr3_link8_follows_joint_motion':motion>0.2,
            'all_control_samples_finite':bool(np.isfinite(np.stack(q_history)).all()),
        }
        # 这是静态碰撞配置 + 机器人实际运动检查；没有真棒孔接触证明。
        report['status']='PASS_FR3_PEG_HOLE_SCENE_ASSEMBLY' if all(report['checks'].values()) else 'FAIL_SCENE_ASSEMBLY'
        print('[FR3_SCENE_SUMMARY] '+json.dumps({
            'status':report['status'],'checks':report['checks'],
            'tip_displacement_mm':motion,'initial_tilt_deg':start['tilt_from_world_down_deg'],
            'final_tilt_deg':final['tilt_from_world_down_deg'],
            'initial_depth_mm':start['tip_depth_mm_signed'],
            'contact_response_tested':False,
        },ensure_ascii=False),flush=True)
    except Exception as exc:
        report['status']='ERROR'
        report['error']=f'{type(exc).__name__}: {exc}'
        report['traceback']=traceback.format_exc()
        print('[FR3_SCENE_ERROR] '+report['error'],flush=True)
    finally:
        try:
            args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print('[FR3_SCENE_REPORT] '+str(args.output),flush=True)
        except Exception as e:
            print('[FR3_SCENE_SAVE_ERROR] '+str(e),flush=True)
        try:
            if env is not None:env.close()
        finally:
            simulation_app.close()
    return 0 if report['status'] in ('PASS_FR3_PEG_HOLE_SCENE_ASSEMBLY','PASS_IK_PREINSERT_ONLY') else 1


if __name__=='__main__':
    raise SystemExit(run())
