# 面向六轴桌面机械臂的视觉感知与容错抓取闭环系统（V2.1）

> 端到端具身智能工程项目：融合 **真实桌面数据集微调 + ONNX Runtime 低延迟实时流 + 同光心 RGB-D 顶层深度切片解堆叠清障（全压/半压随机遮挡自适应） + 6-DOF 正逆运动学与五次多项式插值 + ±7.5N 力限幅夹爪宽度防滑与俯拍视觉入框真机同构双闭环（零仿真真值依赖） + 中文/LLM 多步放入与取出编排 + ROS 2 Jazzy Action + Gazebo Harmonic 3D 物理仿真**。
>
> 📑 **项目路演 PPT（V2.1 · 9 页原生可编辑版，含完整面试演讲备注）**：[docs/Arm_Vision_Grasp_System_V2.1.pptx](docs/Arm_Vision_Grasp_System_V2.1.pptx)  
> 🎬 **Gazebo 3D 实景抓取与自救录屏**：[docs/gazebo_live_grasp_demo.webm](docs/gazebo_live_grasp_demo.webm)  
> ✅ **开箱复现保障**：仓库已随附轻量推理权重（`weights/best.onnx`、`weights/real_desk_best.onnx`）与全部实测 JSON / VMware ROS 2 取证文件，克隆后按第 4 节安装依赖即可直接运行全套 10 项测试与 Gazebo 3D 仿真！

---

## 0. 核心可视化展示

### V2.1 四层闭环系统架构（含 RGB-D 自动清障与零真值双反馈）
![V2.1 系统架构](docs/v2_system_architecture.png)

### Gazebo Harmonic 3D 实景抓取（真实书桌贴图 + 空调遥控器抓取 + ROS 2 实时终端）
![Gazebo 3D 实景抓取](docs/gazebo_real_desk_live_grasp.jpg)

### 真实桌面 113 张检测评估与 12 轮 Gazebo 物理基准
| 真实桌面实拍检测报告（mAP@50 = 96.6%，ONNX 0.016 px） | 12 轮随机化 Gazebo 3D 物理基准（抓起 83.3%，自救放稳 75.0%） |
| :---: | :---: |
| ![真实桌面检测评估](docs/v2_real_desk_report.png) | ![Gazebo 12 轮物理基准](docs/v2_gazebo_physics_report.png) |

---

## 1. 系统整体架构与双域验证设计

本项目采用**「真实世界感知域 + Gazebo Harmonic 3D 物理仿真域」**双闭环验证架构，且核心执行层通过 `ArmInterface` 抽象协议解耦，后续接入实验室六轴真机（CAN/FOC）只需实现同一接口与真机 9 点标定文件：

```text
[中文指令 / 键盘遥操作] -> TaskCommandPlanner (LLM API / 本地解析 + SKILL_REGISTRY 校验)
                                   │
                                   ▼
                 ROS 2 Action (/grasp/pick_and_place, 支持进度 Feedback 与 Cancel)
                                   │
                                   ▼
  ┌─ 感知闭环 ───────────────────────────────────────────────────────────────┐
  │ 俯拍相机 (640x480 / 实拍 1280px) -> LatestFrameSlot 丢旧保新             │
  │ -> ONNX Runtime (CPU ~30 ms, 对齐误差 0.016 px)                          │
  │ -> OBB 最小外接旋转矩形估计 2D 抓取偏航角 yaw                             │
  │ -> 9 点眼在手外单应性标定 (像素 u,v -> 机械臂底座 x,y,z,yaw)              │
  └──────────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
  ┌─ 决策与物理执行闭环 ─────────────────────────────────────────────────────┐
  │ 标准行为树 (TimeoutDecorator -> RetryDecorator -> Sequence + Fallback)   │
  │ -> 置信度三段路由 (高自动 / 中复核 / 低重试)                              │
  │ -> SafeArmWrapper 工作空间防撞软限位 (X/Y/Z 越界硬急停)                   │
  │ -> Kinematics6DOF (解析初值 + DLS 雅可比 <0.5mm + 五次多项式平滑插值)    │
  │ -> Gazebo Harmonic 3D 物理执行 (力限幅夹爪宽度反馈 + 俯拍视觉入框复验) │
  └──────────────────────────────────────────────────────────────────────────┘
```

---

## 2. V2.0 核心实测指标（全部 100% 源自仓库可复现 JSON 与实测日志）

| 验证维度 | 实测核心结果 | 原始证据文件 |
| :--- | :--- | :--- |
| **真实手机实拍桌面数据集（4 类日常物体）** | 167 张原图去重清洗为 **113 张**（90 训 / 23 严格 6 秒场景分组验证，零泄露）；**Precision=92.9%，Recall=96.4%，mAP@50=96.6%，mAP@50-95=62.8%**（茶包/耳机盒/透明喷雾瓶 mAP@50 均 100%，遥控器 86.3%） | `outputs/v2_real_desk_eval_summary.json`<br>`outputs/v2_real_desk_report.png` |
| **PyTorch vs ONNX 部署对齐与速度** | 实拍模型 [real_desk_best.onnx](weights/real_desk_best.onnx) 对齐平均误差 **`0.016 px`**（最大 `0.039 px`），纯 CPU P50 `30.4~36.2 ms`（~30 FPS）；合成模型对齐误差 `0.139 px` | `outputs/v2_real_desk_eval_summary.json`<br>`outputs/stage2_eval_summary.json` |
| **多线程实时流抗过载（FIFO vs Latest）** | 30 FPS 过载压测下，`LatestFrameSlot` 将帧龄 P95 从 `806.9 ms`（持续雪崩）压至 **`78.6 ms`**（降幅 **10.3×**），主动丢弃旧帧保持稳态低延迟 | `outputs/stage3_queue_compare.json`<br>`outputs/stage3_queue_compare.png` |
| **6-DOF 正逆运动学 & 9 点手眼标定** | 全工作空间 FK/IK 最大残差 **`0.0000 mm`**（红线 `< 0.5 mm`），五次多项式起止速度 `0.001 rad/s ≈ 0`；9 点标定平均误差 **`0.732 mm`**（红线 `< 5.0 mm`） | `tests/test_kinematics_6dof.py`<br>`configs/hand_eye_calib.yaml` |
| **Gazebo Harmonic 3D 真实物理随机抓取（12 轮）** | 贴合实拍木纹桌面 + 4 类 3D 刚体随机位姿：**物理抓起离桌率 83.3%（10/12）**，首次放稳成功率 `66.7%` → **行为树物理滑落自救后总成功率 `75.0%`**（Ep 3 实测第 2 次自救成功，落点误差仅 `0.8 mm`！），成功轮次平均分拣误差 **`14.6 mm`** | `outputs/v2_gazebo_physics_benchmark.json`<br>`outputs/v2_gazebo_physics_report.png` |
| **软件在环行为树压力测试（40 轮 SIL）** | 零置信度篡改（采用真实光学白雾失焦退化）：首次成功率 `60.0%` → 自救总成功率 **`80.0%` (+20.0%)**，零盲抓安全处置率 **`85.0%`** | `outputs/stage7_benchmark_summary.json`<br>`outputs/demo_two_acts_grasp.mp4` |
| **ROS 2 Jazzy VMware 真机运行证据** | 完整 10 节点 TF2 坐标树 PDF、自定义 Action `/grasp/pick_and_place`、`/joint_states` 实测 `381.8 Hz`、`/vision/all_detections` 实测 `1.9 Hz`（6 核虚拟机与 Gazebo 并发） | `outputs/ros2_vmware_evidence/` |

---

## 3. 仓库目录结构

```text
arm_vision_grasp_system/
├── configs/
│   ├── sim_v1.yaml                     # 主基线配置（启动安检拦截非法高度/重试/阈值）
│   ├── hand_eye_calib.yaml             # 9 点平面手眼标定矩阵（SIL/桌面测试）
│   └── hand_eye_calib_gazebo.yaml      # Gazebo 俯拍相机专用 9 点标定矩阵
├── src/
│   ├── config_loader.py                # 配置加载与安全红线启动校验
│   ├── onnx_detector.py                # 零 torch/ultralytics 依赖的轻量 ONNX/PyTorch 推理封装
│   ├── grasp_pose_estimator.py         # 前景分割 + OBB 旋转外接矩形 2D 抓取偏航角 yaw 估计
│   ├── realtime_stream.py              # 多线程实时流引擎（支持模拟流 / cv2.VideoCapture 摄像头/视频）
│   ├── hand_eye_calibration.py         # 9 点单应性标定（正逆像素-底座换算）
│   ├── kinematics_6dof.py              # 6-DOF FK/IK（解析+DLS 雅可比）与五次多项式轨迹插值
│   ├── arm_interface.py                # ArmInterface 抽象协议 + SafeArmWrapper 软限位 + 6-DOF SimArm
│   ├── behavior_tree.py                # 标准行为树引擎（Sequence/Fallback/Retry/Timeout + Blackboard）
│   ├── atomic_skills.py                # 4 项标准化原子技能 + 置信度三段路由 + SKILL_REGISTRY
│   ├── task_planner.py                 # 中文/LLM 多步任务编排器（动态校验 SKILL_REGISTRY）
│   ├── grasp_feedback_verifier.py      # 真机同构闭环校验（夹爪反馈宽度防抓空/滑落 + 俯拍视觉入框复验）
│   ├── rgbd_deocclusion.py             # RGB-D 三维高度图重建、顶层深度切片与全压/半压遮挡清障算法
│   ├── grasp_behavior_tree.py          # 抓取任务行为树装配与命令行中文控制入口
│   ├── train_and_export.py             # 仿真数据集微调与 ONNX 对齐导出
│   ├── train_real_desk.py              # 真实实拍桌面集微调、ONNX 对齐与逐类误差分析
│   └── benchmark_and_demo.py           # 40 轮 SIL 压测 + 逐帧真实推理/6-DOF FK 驱动双屏视频录制
├── tools/
│   ├── clean_real_dataset.py           # 实拍照片清洗、同秒连拍去重与 EXIF 1280px 标准化
│   ├── quick_labeler.py                # 轻量 OpenCV 标框工具（支持右键删框与 6 秒分组防泄露划分）
│   ├── auto_prelabel.py                # Human-in-the-Loop 30 张种子训初代模型自动预标剩余样本
│   ├── apply_desk_texture.py           # 一键将手机空白书桌照转为 Gazebo 3D 工作台贴图
│   ├── live_real_desk_demo.py          # 实拍模型实时摄像头/视频流检测与 OBB 抓取角演示
│   ├── download_localsend.py           # LocalSend 局域网原图一键批量下载器
│   └── plot_gazebo_benchmark.py        # Gazebo 3D 物理 Benchmark 三联图生成器
├── ros2_ws/src/
│   ├── arm_vision_grasp_interfaces/    # 自定义 ROS 2 Action 接口包 (PickAndPlace.action)
│   └── arm_vision_grasp_ros2/          # ROS 2 Jazzy + Gazebo Harmonic 完整功能包
│       ├── urdf/desktop_arm_6dof.urdf.xacro      # 与 Kinematics6DOF 1:1 对齐的 6-DOF + 双指 + 相机模型
│       ├── worlds/desktop_grasp_world.sdf        # 贴合实拍木纹桌面的 3D 物理实验台
│       ├── config/{gazebo_bridge.yaml, arm_grasp.rviz, ros2_params.yaml}
│       ├── launch/{gazebo_grasp_sim.launch.py, grasp_system.launch.py}
│       └── arm_vision_grasp_ros2/
│           ├── vision_detector_node.py           # BestEffort QoS 订阅 RGB-D + ONNX + 顶层遮挡分割 + 调试图发布
│           ├── grasp_action_server_node.py       # MultiThreaded Action Server + 自动掀盖清障 + 夹爪宽度防滑 + 视觉入框闭环
│           ├── keyboard_arm_teleop_node.py       # 终端免回车 6-DOF 键盘点动 + 一键自主抓取
│           ├── nl_command_node.py                # 中文/LLM 指挥台（含 occlude 一键随机压盖场景）-> ActionClient
│           ├── spawn_random_scene.py             # 3D 刚体与随机全压/半压未知遮挡几何体生成器
│           └── gazebo_physics_benchmark.py       # 多轮随机 Gazebo 3D 物理抓取自动化 Benchmark
├── tests/                              # 10 个自动化单元测试与离线安检脚本
├── docs/                               # 需求规格、V2.0 验收报告与简历面试话术包
├── requirements.txt                    # 轻量推理部署依赖（无 torch/ultralytics）
└── requirements-train.txt              # GPU 训练与评估附加依赖
```

---

## 4. 快速复现指南

### A. Windows 侧核心算法与全套 10 项自动化验收
```powershell
pip install -r requirements.txt
# 训练/重跑模型时额外安装：pip install -r requirements-train.txt

# 1. 运行全部 10 项单元测试与离线安检
foreach ($t in @(
  'tests.test_config_loader','tests.test_onnx_alignment','tests.test_realtime_stream',
  'tests.test_calibration_and_arm','tests.test_kinematics_6dof','tests.test_v2_core',
  'tests.test_behavior_tree','tests.test_ros2_package','tests.test_gazebo_phase2_offline',
  'tests.test_benchmark_acceptance'
)) { python -m $t; if ($LASTEXITCODE -ne 0) { break } }

# 2. 体验中文多步指令编排与行为树执行（支持接入 LLM API 或离线回退）
# （可选）配置大模型 API（DeepSeek / 通义千问等 OpenAI 兼容接口）：
$env:LLM_API_KEY = "sk-替换成你的真实API_KEY"
$env:LLM_BASE_URL = "https://api.deepseek.com/v1"
$env:LLM_MODEL = "deepseek-chat"
python -m src.task_planner
python -m src.grasp_behavior_tree --command "先把红方块抓到左边，再把绿零件盒放到右边"

# 3. 用笔记本摄像头实时体验真实桌面 4 类物体 ONNX + OBB 抓取角检测
python tools/live_real_desk_demo.py --source 0
```

### B. Ubuntu 24.04（ROS 2 Jazzy + Gazebo Harmonic）3D 物理仿真与 LLM 操控

#### 1. 终端 1：编译并一键启动 Gazebo 3D 六轴机械臂与 RGB-D 视觉系统
```bash
# 将 PROJ 替换为本仓库在 Ubuntu 中的绝对路径（VMware 共享目录示例）
PROJ=/mnt/hgfs/gupao/arm_vision_grasp_system
mkdir -p ~/arm_build && cd ~/arm_build
source /opt/ros/jazzy/setup.bash
colcon build --base-paths "$PROJ/ros2_ws/src"
source ~/arm_build/install/setup.bash

# 方式一：默认启动真实桌面模式（茶包 / 耳机盒 / 喷雾瓶 / 遥控器 + real_desk_best.onnx）
ros2 launch arm_vision_grasp_ros2 gazebo_grasp_sim.launch.py project_root:="$PROJ" scene_mode:=real_desk

# 方式二：开局直接随机投放未知压盖/遮挡几何体（验证 RGB-D 全压/半压自动掀盖清障）
# ros2 launch arm_vision_grasp_ros2 gazebo_grasp_sim.launch.py project_root:="$PROJ" scene_mode:=real_desk occlude:=true

# 方式三：复现标准彩色块 12 轮物理 Benchmark（红方块 / 蓝圆柱 / 绿零件盒 / 黄瓶盖）
# ros2 launch arm_vision_grasp_ros2 gazebo_grasp_sim.launch.py project_root:="$PROJ" scene_mode:=sim
```

#### 2. 终端 2：启动接入 LLM 大模型的中文自然语言指挥台
```bash
PROJ=/mnt/hgfs/gupao/arm_vision_grasp_system
source /opt/ros/jazzy/setup.bash
source ~/arm_build/install/setup.bash

# 方案 A：接入 DeepSeek 大模型（默认兼容接口）
export LLM_API_KEY="sk-替换成你的真实API_KEY"
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_MODEL="deepseek-chat"

# 方案 B：接入阿里云通义千问（Qwen）则取消下面三行注释
# export LLM_API_KEY="sk-替换成你的百炼API_KEY"
# export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
# export LLM_MODEL="qwen-plus"

# 启动中文自然语言指挥台（不设 LLM_API_KEY 时自动无缝回退至离线本地解析器）
ros2 run arm_vision_grasp_ros2 nl_command_node --ros-args -p project_root:="$PROJ"
```

> **指挥台交互示例**：
> - 当终端输出 `📋 任务编排器（llm_api）已拆解为 X 步原子抓取` 即表示大模型 API 生效；
> - **常规多步抓放与取出**：`先把遥控器放到左边，再把茶包放到右边，然后把茶包拿出来`；
> - **一键生成随机遮挡/堆叠测试局**：直接输入 `occlude`（随机全压/半压/散落）、`occlude full`（必含 100% 完全盖住目标）、`occlude half`（半压住目标）或 `random`（恢复无遮挡 4 件套），再输入抓取被压目标的中文指令即可观察自动掀盖清障闭环。

#### 3. 其他可选操控与物理评测命令（在终端 2 运行）
```bash
# 键盘实时点动 6-DOF 机械臂
ros2 run arm_vision_grasp_ros2 keyboard_arm_teleop_node

# 12 轮随机 3D 物理 Benchmark 独立评测（--mode 需与终端 1 的 scene_mode 保持一致）
ros2 run arm_vision_grasp_ros2 gazebo_physics_benchmark --mode sim --episodes 12 --project-root "$PROJ"
```
