# Forge Recover：Cruzr S2 双臂移动搬运与故障恢复

本项目基于 Cruzr S2、MuJoCo、ROS 2 和 Nav2，构建双臂抓取、移动底盘巡线、
多模态状态感知、任务图调度和操作故障恢复的一体化仿真与实机迁移框架。
项目提供可复现的任务入口、配置、测试和实验日志，用于验证从抓取、托举、
路线运输到异常恢复的完整闭环。

## 项目目标

1. 融合 RGB-D 6D 位姿、双臂接触力、夹爪接触和关节跟踪状态，构建带置信度的
   多模态操作信念状态。
2. 构建支持节点在线更新、故障回退、双臂角色切换和任务续接的协作任务图。
3. 实现任务层、双臂协调层和单臂运动层组成的分层规划，并以期望恢复代价和
   CVaR 尾部风险评价候选方案。
4. 支持运输滑落、视觉退化、单臂失效、同步异常和动态障碍下的主动诊断、局部
   重规划与操作恢复。

## 当前能力

- Cruzr S2 URDF/STL、双臂和动力学双指夹爪仿真
- 腰部/头部 RGB-D 相机、视觉检测框、置信度与 6D 位姿显示
- 可选 YOLO 实例分割掩膜与深度/PCA 6D 位姿恢复接口
- 视觉、深度、接触、力和关节状态的可靠性自适应融合
- 阶段条件时序贝叶斯故障后验与期望信息增益主动探测
- 上下文恢复经验图、Beta 成功率更新与经验代价 CVaR 策略选择
- 双臂阻尼最小二乘 IK、RRT-Connect 碰撞规划和同步轨迹
- 信念任务图、在线角色更新、局部回退和任务续接
- 恢复感知期望代价、最小间隙约束和 CVaR 风险评价
- 可复现的接触丢失、运输滑落、视觉遮挡、目标偏移、传感器丢包、
  单臂失效、同步延迟和动态障碍故障
- 运输滑落后的停止、腰部相机低头搜索、视觉重定位、双臂重抓、重新抬升和续运
- 重抓失败重试、单侧失联支撑臂放回和双侧再次掉落恢复
- JSONL 追踪、四组基线、配对随机种子、CSV 聚合和批量实验清单
- Cruzr S2 实机控制端口与安全门控接口

当前系统主线不是单独堆叠检测、任务图和恢复模块，而是建立统一闭环：任务
阶段提供故障转移先验，多模态观测递推故障后验，后验熵驱动信息增益探测，恢复
规划再联合期望代价、上下文经验成功率与 CVaR 尾部风险选择方案。每次更新记录完整后验、
熵和探测信息增益，可用于 B0/B1/B2/Ours 消融及诊断校准评价。

需要跨回合积累恢复经验时显式指定文件：

```bash
python3 scripts/dual_arm_transport_demo.py \
  --fault transport_slip --policy ours \
  --experience-graph results/train/recovery_experience.json
```

正式实验必须先用训练种子生成经验图，再冻结后用于验证和测试；禁止在测试种子上
更新后再报告同一批结果。

未见工件参数域验证：

```bash
python3 scripts/dual_arm_transport_demo.py \
  --workpiece-domain unseen --seed 7 --policy ours
```

训练好的工件分割权重接入：

```bash
python3 scripts/dual_arm_transport_demo.py \
  --workpiece-domain unseen --detector yolo-seg \
  --detector-weights models/workpiece_yolo11s_seg.pt
```

RTX 3050 Laptop 4 GiB 建议训练 `YOLO11s-seg`，使用 640 输入、AMP 和 batch 2～4；
远端虚拟机没有 GPU，只部署导出的 ONNX/OpenVINO 模型。当前仅承诺工作空间与负载
范围内的刚性可抓取工件，透明物、软体、超载、无可行抓取面等情况必须安全拒绝，
不能宣称对任意物体无条件成功。

当前未见参数域已通过 seeds `7、17、27` 的正常运输验证，并通过 seed `7` 的
“未见工件参数 + 随机运输滑落”组合恢复验证。抓取跨度、抓取高度和左右目标均由
检测姿态与工件几何自适应计算，不再固定沿世界坐标轴布置。

## 任务清单与入口

| 任务 | 目标与范围 | 主要入口 | 关键数据或结果 | 当前状态 |
|---|---|---|---|---|
| 相邻双桌双臂搬箱 | 在简化双桌场景中完成双臂接近、托举和运输，支持录制仿真视频 | `scripts/dual_arm_transport_demo.py` | `scripts/cruzr_sim/scenes/`、`results/two_table_video*.jsonl` | 已实现，持续优化动作自然度 |
| 搬运故障诊断与恢复 | 注入滑落、接触丢失、视觉遮挡、同步延迟和动态障碍，执行诊断、重抓与续运 | `scripts/dual_arm_transport_demo.py`、`scripts/run_dual_arm_experiments.py` | `results/fsm_*`、`results/slip_*`、`results/paper/` | 已实现机制闭环，多种子统计仍需扩充 |
| ROS 轨迹提取与回放 | 从 ROS 2 bag 提取地图和实机轨迹，并在 RViz 中显示地图、参考路线和实际轨迹 | `scripts/extract_rosbag_route.py`、`scripts/replay_traj1_rviz.sh` | `data/my_traj1/my_traj1_0.db3`、`data/my_traj1/routes.json` | 已实现 |
| MPPI 底盘路线跟踪 | 使用 Nav2 MPPI 控制器跟踪给定路线，发布底盘位姿、车体标记和轨迹 | `scripts/run_route_only_mppi.py`、`scripts/send_follow_path.py` | `configs/navigation/nav2_mppi_controller.yaml`、`scripts/rviz_bag_view.rviz` | 已实现仿真验证，实机参数待标定 |
| 路线驱动的 MuJoCo 场景 | 将地图中的主要障碍、围墙和参考路线对齐到 MuJoCo，按轮式底盘运动约束驱动机器人 | `scripts/run_rosbag_route_base.py`、`scripts/build_map_obstacles.py` | `data/my_traj1/map_obstacles.json`、`route_alignment.py` | 已实现基础闭环，地图对齐仍需实测校准 |
| ACT 双臂模仿学习 | 使用示范数据训练双臂低层动作策略，验证不同随机种子下的抓取与托举泛化能力 | `scripts/act_transport_eval.py`、`scripts/collect_act_v4.sh` | `models/act_cruzr_preview.ts`、`models/act_cruzr_stats.npz`、`results/act_v4_batch/` | 已完成第一版，成功率与动作幅度仍需提升 |
| 抓取热力图与工件分割 | 根据箱体几何、凸起和视觉分割结果生成抓取质量分布，为双臂抓取点选择提供候选 | `scripts/ggcnn_box_heatmap.py`、`scripts/render_box_qpick_heatmap.py` | `models/ggcnn/`、`datasets/workpiece_seg_v1/`、`runs/segment/` | 原型已实现，尚未完全接入在线搬运闭环 |
| ACT + 强化学习微调 | 在 ACT 预训练策略基础上，以抓取稳定性、托举高度、碰撞和动作平滑度为奖励进行微调 | 后续新增训练入口 | 计划输出强化学习权重、训练曲线和与纯 ACT 的对比结果 | 计划中 |
| LLM 约束恢复决策 | 使用 LLM 在任务图允许的恢复原语中选择高层策略，确定性规划器负责安全校验和执行 | `scripts/cruzr_sim/recovery/llm_adapter.py` | `configs/llm/`、`results/llm_*` | 已有受限接口，不直接控制关节 |
| Cruzr S2 实机迁移 | 将仿真的感知、任务图、MPPI 与双臂策略迁移到实机，并加入限位、急停和看门狗 | `scripts/cruzr_sim/adapters/cruzr_sdk.py` | `configs/deployment/`、`docs/deployment_readiness.md` | 接口骨架已建立，尚未完成实机闭环验收 |

各任务共用同一套 Cruzr S2 模型和实验日志规范，但应分别验收。当前不能把“路线跟踪
成功”“双臂搬运成功”或“ACT 离线验证成功”等同于路线、底盘与双臂操作已经形成完整
实机闭环；组合任务需要分别完成坐标系标定、底盘到站判定、双臂动作触发和安全联锁。

## 目录结构

```text
forge-recover/
├── configs/
│   ├── deployment/                  # 实机部署与验收配置
│   ├── llm/                         # LLM 受限恢复配置
│   ├── navigation/                  # Nav2 MPPI 参数与接口说明
│   ├── default_experiment.json
│   └── dual_arm_experiment.json
├── data/my_traj1/                   # 轻量路线、地图与障碍参数
├── docs/                            # 架构、实验协议和项目执行计划
├── robots/                          # Cruzr S2 URDF 与网格模型
├── scripts/
│   ├── cruzr_sim/
│   │   ├── adapters/                # ROS 2 与真实机器人适配边界
│   │   ├── control/                 # 双臂 IK、夹爪与轨迹执行
│   │   ├── diagnosis/               # 多模态异常检测与主动诊断
│   │   ├── experiments/             # 指标、统计与实验设计
│   │   ├── faults/                  # 可复现故障注入
│   │   ├── perception/              # RGB-D 与多模态状态融合
│   │   ├── planning/                # 分层规划与风险代价
│   │   ├── recovery/                # 故障恢复策略
│   │   ├── scenes/                  # MuJoCo 任务场景
│   │   ├── simulation/              # 仿真执行后端
│   │   └── tasks/                   # 任务图与物理任务执行
│   ├── llm/                         # Qwen 客户端封装
│   ├── run_box_route_mppi.sh        # 搬箱巡线一键入口
│   ├── dual_arm_transport_demo.py   # 双臂搬运主入口
│   ├── run_route_only_mppi.py       # 空载 MPPI 路线入口
│   ├── act_transport_eval.py        # ACT 数据采集与评估
│   └── run_dual_arm_experiments.py  # 批量实验入口
├── tests/                            # 自动化测试
├── third_party/cliport/              # CLIPort 对比实现
├── requirements-repro.txt            # 搬箱巡线复现依赖
├── requirements-plot.txt             # 绘图依赖
└── README.md
```

所有新场景必须放在 `scripts/cruzr_sim/scenes/`。Python 任务代码只负责加载场景、
感知、诊断、规划和控制，不再内嵌大段场景 XML。

## 仿真验收

### 搬箱子巡线一键复现

该任务执行完整组合闭环：双臂抓住并抬起箱子，Nav2 MPPI 根据仓库内置的记录路线
输出 `/cmd_vel`，MuJoCo 按差速轮式底盘约束运动；RViz 同时显示占据栅格、参考路线、
机器人当前位置和实际轨迹。到达终点后机器人继续保持托举，不执行放箱动作。

Ubuntu 22.04 + ROS 2 Humble 安装依赖：

```bash
sudo apt update
sudo apt install -y ros-humble-nav2-controller \
  ros-humble-nav2-mppi-controller ros-humble-rviz2
python3 -m pip install -r requirements-repro.txt
```

一键启动 MuJoCo 与 RViz：

```bash
cd forge-recover
bash scripts/run_box_route_mppi.sh
```

服务器或自动回归使用无界面模式：

```bash
HEADLESS=1 RVIZ=0 bash scripts/run_box_route_mppi.sh
```

复现所需的轻量路线、地图和障碍参数已包含在 `data/my_traj1/`。原始 ROS bag 只用于
重新提取资产，不是运行该组合任务的必要依赖。成功日志应包含
`MPPI BOX TRANSPORT: full route accepted` 和 `mppi_transport_complete`。
复现配置使用 0.25 m 的底盘终点容差；这是移动底盘到站判定，不是机械臂抓取精度。

在项目根目录运行正常双臂运输：

```bash
python3 scripts/dual_arm_transport_demo.py
```

运行运输中随机滑落与自主恢复：

```bash
python3 scripts/dual_arm_transport_demo.py \
  --fault transport_slip --policy ours
```

运行动态障碍恢复：

```bash
python3 scripts/dual_arm_transport_demo.py \
  --fault dynamic_obstacle --policy ours
```

无界面回归：

```bash
MUJOCO_GL=egl PYTHONPATH=scripts python3 scripts/dual_arm_transport_demo.py \
  --headless --fault transport_slip --policy ours --seed 7 --timeout 180
```

抓取规划使用 RGB-D 检测得到的位置和姿态，不使用 MuJoCo 物体真值作为抓取依据。

## 对照方法

| 方法 | 任务模型 | 不确定性 | 主动诊断 | 恢复风险代价 | 角色切换 |
|---|---|---:|---:|---:|---:|
| B0 | 固定 FSM | 否 | 否 | 否 | 否 |
| B1 | 确定性任务图 | 否 | 否 | 否 | 否 |
| B2 | 信念任务图 | 是 | 是 | 否 | 否 |
| Ours | 信念任务图 | 是 | 是 | 是 | 是 |

机制级运输滑落先导实验中，B0/B1 最终位姿失败，B2/Ours 完成恢复。该结果只用于
验证实验链路，不能替代多种子统计。

## 批量实验与评估

生成 30 个配对种子、三档严重度和四种方法的批量实验清单：

```bash
PYTHONPATH=scripts python3 scripts/generate_research_manifest.py \
  --trials 30 --output results/paper/research_manifest.json
```

运行小规模先导实验：

```bash
MUJOCO_GL=egl PYTHONPATH=scripts python3 scripts/run_dual_arm_experiments.py \
  --faults transport_slip vision_occlusion synchronization_delay \
  --severities 0.5 1.0 1.5 --seeds 1000 1001 1002 \
  --output results/pilot
```

正式实验每个“方法-故障-严重度”单元至少运行 30 个相同配对种子，报告成功率、
恢复率、故障分类准确率、规划与执行时间、同步误差、最小间隙、回退深度、重规划
次数、95% 置信区间、效应量和 CVaR。训练、验证和测试种子必须分离。

## 测试

```bash
cd ~/robosuite_ws/dual_recovery
PYTHONPATH=scripts python3 -m pytest -q tests
```

当前完整回归：

```text
97 passed
```

运输滑落闭环已通过种子 7、17、27 的机制级物理回归，分别覆盖直接恢复、单侧
失联后支撑臂放回，以及双侧再次掉落后的视觉重试。

## 实机接入边界

真实 Cruzr S2 通过 `RobotCommandPort` 接入，任务图、诊断与规划层不直接依赖
优必选 SDK。所有关节命令必须经过 `SafetyGatedCommandPort`，检查操作员使能、
关节数量、有限值、关节限位、最大单步变化和最短执行时间。

统一的 `DualArmExecutionBackend` 为任务算法与执行设备解耦提供迁移边界：

- `scripts/cruzr_sim/tasks/execution_backend.py`：统一数据结构和执行接口。
- `scripts/cruzr_sim/simulation/execution_backend.py`：`MuJoCoDualArmBackend`，负责
  仿真观测、双臂规划、插值路点执行、夹爪和相机视角控制。
- `scripts/cruzr_sim/adapters/cruzr_sdk.py`：`CruzrSdkBackend`，负责以后封装优必选
  SDK 或 ROS 2 控制接口。

当前多模态诊断观测、腰部低头搜索和全部双臂夹爪命令已经迁移到 MuJoCo 后端，
轨迹执行仍在分阶段迁移。诊断中的物体位姿来自缓存的 RGB-D 检测结果，MuJoCo
物体真值只保留在调试元数据和物理验收中，不作为抓取与故障判定依据。
实机骨架默认禁止动作；双臂同步路点须左右两侧全部通过安全校验后才下发，避免
单侧已运动而另一侧命令被拒绝。

实机验证顺序为：只读遥测、离线回放、电机关闭联调、单臂低速空载、双臂空载、
软物体抓取，最后才启用故障恢复。完成碰撞约束、看门狗、SDK 返回码检查和独立
急停验收前，不允许自动执行恢复轨迹。

## 文档

- `docs/dual_arm_research_protocol.md`：研究假设、对照组和统计要求
- `docs/project_execution_plan.md`：项目执行、复现实验和实机接入计划
- `docs/architecture.md`：系统架构与模块边界
- `docs/experiment_protocol.md`：单臂前期实验协议

LLM API 不是核心方法依赖。若后续加入 LLM，只允许生成高层恢复原语候选，轨迹、
碰撞安全和执行权限仍由确定性规划器与安全层控制。
