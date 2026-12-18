# FR3 Peg-in-Hole

基于多视角 RGB-D 感知、几何记忆与 PPO
强化学习的 Franka FR3 自主精密插孔系统。

本项目基于 NVIDIA Isaac Lab 构建，
实现随机单孔插入与六孔阵列指定目标插入任务。

## Experimental Results

| Task | Success | Success Rate |
|---|---:|---:|
| Single-hole insertion | 93/100 | 93% |
| Six-hole insertion | 85/100 | 85% |

实验采用独立随机场景，从固定 HOME 位姿启动，
目标位置及棒安装位姿随机化。

单孔达到 90% 的样本成功率目标。
六孔直接迁移单孔冻结策略权重，
无需额外 PPO 训练。

上述结果为原冻结方案的仿真候选成功率，
不代表真实机器人部署认证。

## Method

系统采用视觉感知与强化学习相结合的闭环控制架构：

- Multi-view RGB-D Perception：
  全局斜视相机粗定位与腕部相机精细定位。
- Geometric Memory：
  基于视觉、关节编码器和正向运动学的几何记忆。
- PPO Policy：
  30 维观测，128×128 MLP，
  输出 XYZ/Rx/Ry 五维自主动作。
- Adaptive Action Scaling：
  根据感知状态自适应调整平移动作尺度。
- Multi-hole Target Association：
  六孔阵列识别及跨相机目标孔身份关联。

在线策略不直接读取随机棒、孔的真实位姿，
不使用 Oracle 方向纠偏。

## Task Configuration

| Parameter | Value |
|---|---|
| Robot | Franka FR3 |
| Simulator | Isaac Lab 2.3.1 |
| Peg diameter | 20 mm |
| Peg length | 40 mm |
| Hole diameter | 23 mm |
| Hole depth | 30 mm |
| Required insertion depth | 20 mm |
| Position randomization | 100 × 100 mm |
| Peg mounting XY perturbation | ±5 mm |
| Peg mounting Rx/Ry perturbation | ±1° |
| Six-hole layout | 2 × 3 |
| Hole spacing | 30 mm |

## Demo

单孔与六孔自主插孔演示：

- [Demonstration Videos](./videos/)
- [Experimental Results](./results/)
- [Technical Report](./docs/REPORT.md)

## Quick Start

### Requirements

- Linux / NVIDIA DGX Spark
- NVIDIA GPU and Docker
- Python 3.11+
- Original pinned Isaac Lab 2.3.1 Docker image
- Official Franka FR3 assets

### Single-hole

```bash
cd single_hole

bash run.sh verify
bash run.sh check
bash run.sh smoke
```

运行随机场景：

```bash
bash run.sh infer
```

### Six-hole

```bash
cd six_hole

bash run.sh verify
bash run.sh check
bash run.sh smoke
```

指定目标孔：

```bash
bash run.sh infer --target 3
```

复现指定场景：

```bash
bash run.sh infer --seed 1867658099 --target 3
```

两个工程分别独立运行，均加载冻结策略权重，
不进行额外训练。

当前入口支持无界面仿真运行，
尚未提供实时 GUI。运行前需准备对应的
冻结容器镜像和机器人资产，并接受 NVIDIA 相关条款。

## Repository Structure

```text
FR3_PegInHole/
├── single_hole/    # 单孔完整推理工程
├── six_hole/       # 六孔完整推理工程
├── experiments/    # 历史训练、评估及验证实验
├── results/        # 实验结果与失败案例
├── videos/         # 仿真演示视频
├── docs/           # 技术报告
└── README.md
```

## Reproducibility

仓库保留冻结策略权重、实验配置、
独立随机测试结果及历史验证材料。

单孔与六孔工程均采用原冻结 PPO 权重。
历史独立测试结果与重构后的单场景运行验证
分别记录，不将单次演示视为新的成功率实验。
