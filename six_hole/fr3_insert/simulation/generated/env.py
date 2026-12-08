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
parser.add_argument('--mode', choices=('formal-phase1a', 'preview', 'joint-smoke', 'ik-smoke', 'ik-xy', 'ik-preinsert', 'ik-contact-probe', 'gravity-hold', 'rgbd-smoke'), default='preview',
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
if args.mode != 'formal-phase1a':
    raise SystemExit('SIXHOLE_HR_INFERENCE_ONLY')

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
if args.wrist_view_preset != 'legacy' and not (args.mode in ('rgbd-smoke','formal-phase1a') or args.rgbd_nearhole):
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
import sixhole_runtime
from fr3_sim.perception.wrist_mount import side_wrist_mount  # noqa: E402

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
    sixhole_runtime.create_plate(stage, episode, HOLE_PATH, WALL_PATH, geom, make_box, apply_collision)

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
    return sixhole_runtime.inspect_plate(stage, episode, disabled, HOLE_PATH, WALL_PATH, PEG_PATH, geom)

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
    action_space = 5 if args.mode=='formal-phase1a' else 7
    observation_space = 42 if args.mode=='formal-phase1a' else 14
    state_space = 0
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=SIM_DT, render_interval=DECIMATION)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=3., replicate_physics=True)
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path='/World/envs/env_.*/Robot',
        spawn=sim_utils.UsdFileCfg(usd_path=FR3_USD,
            activate_contact_sensors=(args.mode in ('ik-contact-probe','formal-phase1a'))),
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
        self.episode_truth = sixhole_runtime.sample_scene(geom, args.seed)  # private scene only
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
        if len(self.arm_ids)!=7 or len(self.link8_ids)!=1 or self.robot.num_joints!=(7 if args.mode=='formal-phase1a' else 9):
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
        # No RigidBodyAPI on Hole and NO running USD collider edits.
        self.tip_link_local_m, self.axis_link_local = make_peg_on_link8(stage, self.episode_truth)
        # FR3 插入时棒只是 link8 的子碰撞形状。传感器只能绑父刚体，
        # 不能以 PegCollider 为独立刚体创建 ContactSensor。
        self.peg_contact_sensor = None
        self.rgbd_cameras = {}
        self.wrist_camera_mount = None  # 仅 RGBD 诊断使用的*固定相机外参*
        if args.mode in ('rgbd-smoke','formal-phase1a') or args.rgbd_nearhole:
            # 光照只在RGBD测试中启用；普通20mm接触与预插入基线的场景保持不变。
            light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.85, 0.85))
            light_cfg.func('/World/RGBD_Smoke_Light', light_cfg)
            UsdGeom.Xform.Define(stage, ENV_ROOT + '/Sensors')
        if args.mode in ('ik-contact-probe','formal-phase1a'):
            link = stage.GetPrimAtPath(LINK8_PATH)
            if not link.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError('接触监测要求 link8 是刚体')
            if not link.HasAPI(PhysxSchema.PhysxContactReportAPI):
                raise RuntimeError('link8 没有 PhysxContactReportAPI，禁止物理插入')
        disabled = deactivate_factory_gripper_colliders(stage)
        if args.mode=='formal-phase1a':
            # One PRE-PhysX, fixed asset topology change in private diagnostic only.
            # Original main scene and Stage0 remain untouched.
            from flange_only_scene import apply_flange_only
            self.flange_surgery_report=apply_flange_only(
                stage,ROBOT_ROOT,LINK8_PATH,PEG_PATH,disabled)
        self.usd_checks = inspect_collision_stage(stage, self.episode_truth, disabled)
        if args.mode != 'rgbd-smoke':
            print('[FR3_SCENE_USD_CHECK] '+json.dumps(self.usd_checks, ensure_ascii=False), flush=True)
        # 环境克隆必须发生在源环境已有完整几何之后。
        self.scene.clone_environments(copy_from_source=False)
        if self.device == 'cpu':
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations['robot']=self.robot
        if args.mode in ('rgbd-smoke','formal-phase1a') or args.rgbd_nearhole:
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
        if args.mode in ('ik-contact-probe','formal-phase1a'):
            # 单源刚体→两种静态孔碰撞体。2.3.1 的过滤接口与独立夹具一致。
            self.peg_contact_sensor = ContactSensor(ContactSensorCfg(
                prim_path=LINK8_PATH, update_period=0.0, history_length=16,
                debug_vis=False,
                filter_prim_paths_expr=[WALL_PATH, HOLE_PATH+'/Pedestal'],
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
        if args.mode=='formal-phase1a' and hasattr(self,'_phase1_curriculum_q'):
            q[:,self.arm_ids]=self._phase1_curriculum_q.reshape(1,7)
        dq=self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(q, dq, None, env_ids)
        if hasattr(self, '_anchor'):
            self._anchor[env_ids]=q
            self._ref[env_ids]=q
            if args.mode=='formal-phase1a':
                self._pd_target[env_ids]=q
                self._bias[env_ids]=0.
                # Reset writes q but the IsaacLab actuator target buffer
                # can still contain all-zero targets until the first control
                # step. Preload the nominal q-hold BEFORE any PhysX tick.
                self.robot.set_joint_position_target(q, env_ids=env_ids)
                cached=self.robot.data.joint_pos_target[env_ids]
                if not torch.allclose(cached[:,self.arm_ids],q[:,self.arm_ids],atol=1e-6,rtol=0):
                    raise RuntimeError('PHASE1A_RESET_ACTUATOR_TARGET_NOT_SYNCED')
            self._pd_target[env_ids]=q
            self._bias[env_ids]=0.
            self._step_number=0
            if hasattr(self, '_ik_ref'):
                self._ik_ref[env_ids]=q
        # Formal mode: true runtime physical reset. No training without audit.
        if args.mode=='formal-phase1a' and hasattr(self,'_formal_stack'):
            self._formal_stack.reset()
        # Legacy diagnostics retain static-once initialization.

    def _pre_physics_step(self, actions):
        if not hasattr(self,'_formal_stack'):
            raise RuntimeError('FORMAL_RUNTIME_NOT_ATTACHED')
        self._formal_stack.pre_physics(actions)
        return

    def _apply_action(self):
        self.robot.set_joint_position_target(self._pd_target)

    def _get_observations(self):
        return {'policy':self._formal_stack.observe() if hasattr(self,'_formal_stack')
                          else torch.zeros((1,42),dtype=torch.float32,device=self.device)}

    def _get_rewards(self):
        if not hasattr(self,'_formal_stack'):
            return torch.zeros(1,device=self.device)
        # Idempotent scorer supports either _get_rewards/_get_dones call order
        # across IsaacLab versions. It runs once per physics step.
        self._formal_stack.private_reward_after_step()
        return torch.tensor([self._formal_stack.last_reward['reward']],dtype=torch.float32,device=self.device)

    def _get_dones(self):
        bad=~torch.isfinite(self.robot.data.joint_pos).all(dim=-1)
        timeout=self.episode_length_buf>=self.max_episode_length-1
        if not hasattr(self,'_formal_stack'):
            return bad,timeout & ~bad
        st=self._formal_stack
        st.private_reward_after_step()  # actual post-physics reward + contact event
        t=bool(st.last_reward.get('terminated',False))
        tr=bool(st.last_reward.get('truncated',False))
        if bool(timeout.any()) and not t and not tr:
            raise RuntimeError('UNHANDLED_SIM_TIME_LIMIT_P1A')
        term=bad | torch.tensor([t],device=self.device)
        trunc=torch.tensor([tr],device=self.device) & ~term
        return term,trunc


    def get_rgbd_sensor_observation(self):
        """传感器白名单：仅 q/dq 和三台 Camera 的 RGB/深度，不读取孔/棒真值。

        此函数是未来学生 policy 的候选接口，但本阶段只做冒烟测试：
        不训练、不用相机估计孔心、不替代既有 engineering-oracle 控制器。
        返回 torch Tensor；数据不会调用 measure_peg_tip_oracle()、USD Xform 或 PhysX 场景查询。
        """
        if not (args.mode in ('rgbd-smoke','formal-phase1a') or args.rgbd_nearhole) or set(self.rgbd_cameras) != set(RGBD_CAMERA_NAMES):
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
        if not (args.mode in ('rgbd-smoke','formal-phase1a') or args.rgbd_nearhole):
            raise RuntimeError('NO_RGBD_SCENE')
        for name, (eye, target) in RGBD_RIG.items():
            cam = self.rgbd_cameras[name]
            eye_t = torch.tensor([eye], dtype=torch.float32, device=self.device)
            target_t = torch.tensor([target], dtype=torch.float32, device=self.device)
            cam.set_world_poses_from_view(eyes=eye_t, targets=target_t)



    def sample_peg_contact_forces(self):
        raise RuntimeError('SIXHOLE_CONTACT_SCHEMA_NOT_SINGLE_HOLE; use diagnostic plate sensor')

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















if __name__=='__main__':
    if args.mode=='formal-phase1a':
        from sixhole_eval_entry import run_sixhole
        raise SystemExit(run_sixhole(args,FR3PegHoleSceneCfg,FR3PegHoleSceneEnv,RGBD_RIG,geom,MOUNT_PATH,simulation_app))
    raise SystemExit('SIXHOLE_E_EVAL_ONLY')
