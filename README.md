# FR3 Peg-in-Hole

基于多视角 RGB-D、几何记忆与 PPO 的 Franka FR3 自主精密插孔仿真。

| 任务 | 原冻结独立随机测试 |
|---|---|
| 单孔 E | 93/100 候选成功，7 次危险终止 |
| 六孔 HR | 85/100；独立工程待补充 |

单孔原 E 组已在 DGX Spark 实际运行并录像。当前 `single_hole/` 为源码重构候选：权重不变、已通过离线一致性检查，**实际 PhysX 复验待完成**。93% 属于原冻结 E 组，不是重构候选重新测得的成功率。

[演示视频](videos/single_hole.mp4) · [实验结果](results/single_hole/summary.json) · [技术报告](docs/REPORT.md)

## Quick start

在具备原冻结 Isaac Lab 2.3.1 镜像、Docker/NVIDIA GPU 环境和官方 FR3 资产的 Linux/DGX Spark 上，Python 3.11+：

```bash
cd single_hole
bash run.sh verify              # 文件完整性
bash run.sh check               # 宿主环境检查，不启动仿真
bash run.sh smoke --dry-run     # 仅显示启动命令
bash run.sh                     # 原成功种子的一次自主插孔（重构候选）
bash run.sh infer               # 一个新随机场景
bash run.sh infer --seed 123    # 指定一个场景
```

运行只加载冻结权重，不训练。运行输出在 `single_hole/outputs/`。源码、权重和必要标定以只读方式挂载，不挂载历史测试资料或私有种子计划。宿主共享锁、镜像 ID 校验和安全终止保留。需先接受 NVIDIA EULA/隐私条款；不自动拉取镜像、不提供实时 GUI。

## Repository

```text
single_hole/
  assets/          # 固定运动学标定
  checkpoints/     # E_100734.pt
  configs/         # 单次推理及原预检摘要
  environment/     # 冻结容器环境
  fr3_insert/      # 按功能组织的最终推理源码
  scripts/         # 启动、环境、运行结果检查
  run.sh           # 一键入口
  pyproject.toml
experiments/
  single_hole/     # 训练、测试、审计、冻结原版、溯源
results/
  single_hole/     # 93/100原始汇总及失败索引
videos/            # 真实录像
docs/REPORT.md    # 技术报告
```

核心源码入口：`fr3_insert/env.py`（场景）、`inference.py`（任务循环）、`runtime.py`（闭环）、`perception.py`（视觉）、`memory.py`（几何记忆）、`observation.py`（30D编码）、`policy.py`（PPO）、`control.py`（动作）、`kinematics.py`（运动学）、`metrics.py`（评分）。详细索引见报告。

## Original frozen evaluation

需要复现已实测的原 E 组，使用外部实验入口（自动解压原冻结源码，不使用重构候选）：

```bash
bash experiments/single_hole/run.sh eval --num-scenes 10
bash experiments/single_hole/run.sh eval --protocol independent100
bash experiments/single_hole/run.sh demo
```

单孔完整原始轨迹及录像帧另存；[证据索引](experiments/single_hole/release_evidence.json)。不需要重跑100场作为安装步骤。历史训练代码仅供追溯，不宣称全训练可一键复现。公开发布前确认教师及第三方资产/代码分发权限。
