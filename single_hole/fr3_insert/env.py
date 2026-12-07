"""FR3 env: final E inference implementation."""
from __future__ import annotations

# Env
import argparse
import json
import math
import time
import traceback
from pathlib import Path

# Isaac Lab 要求 AppLauncher 在导入 omni / pxr 等 Kit/PhysX 依赖之前运行。
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='FR3 single-hole autonomous insertion')
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--steps', type=int, default=4300)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# The only supported scene profile is the frozen E evaluation profile.
args.mode = 'formal-phase1a'
args.wrist_view_preset = 'compact_up20'
args.gravity_ff = 'off'
args.mount_obs_offset_mm = None
args.mount_obs_q_file = None
args.rgbd_nearhole = 0
args.diagnostic_truth_sidecar = False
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
from fr3_insert import task_geometry as geom  # noqa: E402
from fr3_insert.wrist_mount import side_wrist_mount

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
            from fr3_insert.scene_validation import apply_flange_only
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
        # Frozen formal scene: position targets only here; nominal feedforward
        # is provided separately by the legal runtime.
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


if __name__=='__main__':
    from fr3_insert.inference import run_inference as run_phase1a
    raise SystemExit(run_phase1a(args,FR3PegHoleSceneCfg,FR3PegHoleSceneEnv,
                                RGBD_RIG,geom,MOUNT_PATH,simulation_app))
