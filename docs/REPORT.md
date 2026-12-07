# 单孔技术报告与复现说明

## 1. 任务与方法

在 Isaac Lab 中使用 Franka FR3，棒直径 20 mm、长度 40 mm，孔直径 23 mm、深度 30 mm，目标有效插入至少 20 mm。固定 HOME 起始，孔中心在 100 × 100 mm 范围内随机，安装 XY 各 ±5 mm、Rx/Ry 各 ±1° 为当前实验扰动范围，正式要求仍须教师确认。

固定 RGB-D 粗定位、腕部 RGB-D 精定位，结合关节位置速度、标称运动学和几何记忆，构建 30 维结构化观测。PPO Actor 自主输出 XYZ 与 Rx/Ry 五维增量。远距合法新鲜粗定位使 XY 尺度平滑由 0.09 mm 增至 0.18 mm，Z 保持 0.12 mm 尺度，旋转尺度 0.000175 rad；方向由 Actor 决定。标称 IK 输出关节目标。保持边下降边纠偏，不新增独立规则控制器。

在线控制不直接输入真实孔棒位姿；私有几何用于隔离的评分、诊断和历史训练奖励等，具体权限边界见第 5 节。RGB 辅助筛选仍存在，不称为全流程仅使用 Depth。

## 2. 源码与运行结构

`single_hole/fr3_insert` 只包含最终单孔推理所需实现，按功能合并并移除不参与原 E 评估的训练更新、特权课程复位、旧场景控制/诊断入口。原冻结运行源码完整保存在 `experiments/single_hole/archive/frozen_runtime.zip`。本次重构改变源码字节、导入及容器路径，使用独立新哈希，不冒充原 E 的已实测模块身份。

| 模块 | 职责 |
|---|---|
| env.py | Isaac Lab 场景、传感器、物理步进 |
| inference.py | 固定 HOME 初始化、权重加载及单次闭环推理 |
| runtime.py | 感知、观测、策略动作与评分的协调 |
| perception.py | 孔/棒几何检测、粗定位、局部相对估计 |
| rgbd_primitives.py | 内存中的深度反投影、平面/圆柱拟合 |
| memory.py | 静态腕部先验、几何记忆和跨视角一致性 |
| observation.py | 合法观测及30维编码 |
| policy.py | 原 Actor-Critic 网络及确定性动作，不包含优化器更新 |
| control.py | 五维增量映射、接触及安全约束 |
| kinematics.py | 标称 FK/Jacobian/IK、标称静态质量模型 |
| metrics.py | 保留在线终止、私有评分及原 reward 相关计算（没有训练入口） |
| task_geometry.py / wrist_mount.py | 任务几何、固定腕部标定 |
| scene_validation.py / sensor_io.py | 初始化拓扑/质量及标称几何检查 |
| provenance.py | 新源码运行身份检查 |

## 3. 使用与复现

参照顶层 README。一键入口 `bash single_hole/run.sh` 执行单次候选推理；`infer` 执行一个指定或新随机种子；原100场评估与录像入口仅在 `experiments/single_hole/run.sh`，自动解压原冻结运行工程，输出保留在外部实验目录的 `.frozen_runtime/outputs/`。正式候选不依赖该归档。

环境为原冻结 `nvcr.io/nvidia/isaac-lab:2.3.1`，镜像 ID 及环境元数据保存在 `single_hole/environment/host_image_metadata.json`；宿主 Python 3.11+、Docker及GPU容器运行环境、官方 FR3 USD 资产访问能力。没有伪造 pip 依赖锁，也不自动拉取镜像。`scripts/setup.sh` 只检查现有环境。原 DGX 路径存在时使用原共享 `.formal.lock`；其他宿主可用 `--lock`。候选仅挂载核心包、固定资产、冻结权重、原预检的必要摘要与当前输出，不挂载宿主私有复位计划或历史实验。

## 4. 实验结果

| 测试 | 数值 |
|---|---|
| 冻结权重 | 100734 步 |
| 独立评估 | 93/100 候选成功，7 危险终止 |
| Wilson 95% 区间 | 86.25%–96.57% |
| 评估期间 PPO 更新 | 0 |
| RC1 smoke | 1335 步，20.1495 mm，无危险终止（RC2 修复自动复位检查后离线复核） |
| RC3 录像 | 1336 步，20.1434 mm，无危险终止，446 帧 |
| 物理认证 | `physical_success_certified=false` |
| 碰撞认证 | `collision_response_audited=false` |

数据见 [汇总](../results/single_hole/summary.json)、[逐场景 CSV](../results/single_hole/cases.csv)、[失败索引](../results/single_hole/failures.json)。七个失败均为 `ENCODER_OR_CONTACT_SAFETY_STOP`，编号 019、024、042、043、092、095、097；原报告保存在 `experiments/single_hole/evaluation/independent100/cases/`。不排除失败，不重新筛选独立 100 的结果。历史原始归档中记录 300 个 case pins 与 106759 条控制记录的复核结果。

录像见 [MP4](../videos/single_hole.mp4) 与 [录像报告](../experiments/single_hole/demo/demo_result.json)。录制只在 demo 模式启用独立采集入口，每 3 个策略步读取原三路 RGB，正式评估入口不变。原帧与完整轨迹另存。录像不是额外独立随机样本。

## 5. 权限与物理边界

静态审计、A/B/C 动态权限诊断、正负预检、孔口及孔底阻挡诊断已完成候选审查。

- A/B/C：3 个固定 HOME 附近场景，A 改孔位，B 改安装扰动，C 固定合法输入、替换/屏蔽私有字段。每场景 8 次真实 observe；控制反事实的 Actor 输入、动作、尺度、IK 等逐字段一致，未推进策略物理步。该证据不覆盖所有近孔/接触控制分支或隐藏接口。
- 物理诊断：底部 11125 样本、孔口 5089 样本，均通过限定的接触候选、表面和几何边界检查；底部最大重叠上界约 0.00170 mm。诊断不计入成功率，不证明所有物理子步无穿透。
- 具体结果：[权限汇总](../experiments/single_hole/audits/permission/results/summary.json)、[物理汇总](../experiments/single_hole/audits/physics/results/summary.json)；正式标志保持 false。
- 教师仍需确认：训练中私有标量奖励、课程复位和评分权限、RGB 辅助筛选、安装扰动范围、物理/安全正式验收标准与发布权限。

## 6. 证据与版本边界

原 RC3 的文件可通过 [迁移索引](../experiments/single_hole/provenance/relocation_map.json) 定位到字节一致的原文件或归档成员；完整原始100场轨迹及录像帧另存，见 [证据索引](../experiments/single_hole/release_evidence.json)。权限、物理和 smoke 完整原始归档仍需从 DGX 补齐。历史路径和原认证标志保留，不将原审计直接当成重构版认证。

重构候选已完成原100场景106759条观测的Actor CPU推理对照（新旧完全相同，和历史GPU记录最大绝对差约1.79e-7）、全部尺度映射对照（与历史记录一致）、12个真实腕部RGB-D样本的棒/孔/相对估计对照、100组FK/Jacobian/IK对照（相同离线测试限位，不是完整原关节指令复现）、1000组编码及评分函数对照。可复核 [离线报告](../experiments/single_hole/provenance/refactor_offline_checks.json) 与 [测试源码](../experiments/single_hole/tests/test_refactor_equivalence.py)。这些检查不覆盖完整连续传感器—物理闭环；DGX当前不可用，候选实际 PhysX 复验待完成。不能宣称新代码重新测得93%，不能宣称实时GUI或真机验证完成。

第三方：依赖 NVIDIA Isaac Lab/Isaac Sim、官方 FR3 资产及其容器 Python 库，未在仓库中复制官方 USD 或容器。原 FR3 项目及历史代码的授权/来源需教师确认后公开；本次未添加未经核实的许可证。
