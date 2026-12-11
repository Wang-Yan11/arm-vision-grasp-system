# 基于 YOLO+ONNX 与 ROS 2 (Jazzy) 的桌面视觉感知与六轴机械臂抓取闭环系统

![ROS 2 系统架构与双层解耦设计](docs/ros2_architecture.png)

> **核心设计**：采用**“轻量纯 Python 算法引擎 + 统一机械臂插槽（`SimArm`/`RealArm`）+ ROS 2 Jazzy 接入层”**解耦架构。  
> 完整贯通 **数据集构建 → RTX 5060 微调 YOLO → ONNX 导出与精度对齐 → `Latest` 实时流低延迟压测 → 9 点手眼标定与防撞软限位 → 行为树/LLM 原子技能与混沌故障自救 → ROS 2 Jazzy 多节点联调 → 40 轮 Benchmark 与双段演示视频交付**。

---

## 一、实测核心指标汇总（本机 RTX 5060 + 纯 CPU ONNX 实测）

| 模块 | 关键评测项 | 实测指标 | 工程意义 |
| :--- | :--- | :--- | :--- |
| **模型精度与对齐** | YOLO 微调 + PyTorch vs ONNX 框对齐 | `mAP@50 = 100.0%`；133 框平均误差 **`0.139 px`** | 满足 `REQ-02 (< 2.0 px)`，转换无损 |
| **边缘/虚拟机加速** | 纯 CPU 下 PyTorch vs ONNX Runtime | P50 **`38.0 ms → 28.2 ms`**（热跑推理 `15.6 ms`） | 无独显 VMware 也能稳过 `30 FPS` 红线 |
| **实时流防卡顿** | `30 FPS` 过载下 `FIFO` vs `Latest` 帧龄 P95 | **`1387.6 ms → 84.1 ms`**（**降幅 16.5×**） | 彻底消除画面积压导致的“抓空气”延迟 |
| **手眼标定与安全** | 9 点平面单应标定 & 工作空间软限位 | 平均误差 **`0.732 mm`**；超界/撞桌 **100% 急停** | 满足 `REQ-04 (< 5.0 mm)`，真机零撞桌风险 |
| **容错与自救压测** | 40 轮综合混沌 Benchmark | 单次 `60.0%` → 加自救 **`80.0%` (+20%)**；安全处置 **`90.0%`** | 抓空碰歪自动重拍补抓；连败自动留存证据包 |

---

## 二、标准工程目录结构
```text
arm_vision_grasp_system/
├── configs/                  # YAML 参数中心（版本号 + 单位 + 标定矩阵）
│   ├── sim_v1.yaml           # V1.0 模拟臂配置（后续实验室真机只需新增 real_arm_v1_5.yaml）
│   └── hand_eye_calib.yaml   # 9 点平面手眼标定 3x3 矩阵与重投影误差
├── docs/                     # 交付文档包（需求规格 / 架构图 / 测试报告 / 简历面试包）
│   ├── 01_requirements.md
│   ├── 02_test_and_delivery_report.md
│   ├── 03_resume_and_interview_kit.md
│   └── ros2_architecture.png
├── src/                      # 轻量级核心引擎（运行时零 PyTorch 重依赖！）
│   ├── config_loader.py      # YAML 加载与 4 条开机安全安检
│   ├── generate_desktop_dataset.py
│   ├── train_and_export.py   # RTX 5060 微调 + ONNX 导出与三引擎测速
│   ├── onnx_detector.py      # 独立 ONNX 检测器（Letterbox + 按类 NMS + 坐标还原）
│   ├── realtime_stream.py    # 多线程 30 FPS 实时流 + LatestFrameSlot 对比压测
│   ├── hand_eye_calibration.py
│   ├── arm_interface.py      # ArmInterface 插槽 + SafeArmWrapper 软限位 + SimArm
│   ├── atomic_skills.py      # 4 个 LLM 规范原子技能 + 置信度三段路由
│   ├── grasp_behavior_tree.py# 行为树 + 4 步失败重规划 + 故障证据包存证
│   └── benchmark_and_demo.py # 40 轮全自动 Benchmark + 两段戏演示视频录制
├── ros2_ws/                  # ROS 2 Jazzy 标准功能包（ament_python）
│   └── src/arm_vision_grasp_ros2/
└── tests/                    # 7 套全链路自动化冒烟与回归测试
```

---

## 三、一键复现命令

### 1. Windows（RTX 5060 开发与全链路验证）
```powershell
# 激活环境后，在项目根目录依次运行：
python -m src.generate_desktop_dataset      # 生成桌面 4 类工件数据集
python -m src.train_and_export              # RTX 5060 微调 YOLO + 导出 ONNX 对齐压测
python -m src.realtime_stream --compare     # 压测 FIFO vs Latest 队列并出图
python -m src.arm_interface                 # 手眼标定 + 机械臂安全抓取轨迹演示
python -m src.grasp_behavior_tree --demo-all# 四大场景混沌演练 + 故障证据包
python -m src.benchmark_and_demo            # 40 轮自动 Benchmark + 两段戏演示视频 .mp4

# 全仓库 7 套自动化回归测试：
python -m tests.test_config_loader
python -m tests.test_onnx_alignment
python -m tests.test_realtime_stream
python -m tests.test_calibration_and_arm
python -m tests.test_behavior_tree
python -m tests.test_ros2_package
python -m tests.test_benchmark_acceptance
```

### 2. VMware Ubuntu 24.04（ROS 2 Jazzy 节点联调与 `rosbag2` 录包）
```bash
sudo apt update && sudo apt install -y python3-opencv python3-yaml python3-pip
pip install --break-system-packages onnxruntime

source /opt/ros/jazzy/setup.bash
cd ~/arm_vision_grasp_system/ros2_ws
colcon build --symlink-install --packages-select arm_vision_grasp_ros2
source install/setup.bash
ros2 launch arm_vision_grasp_ros2 grasp_system.launch.py

# 另一终端验证通信、触发抓取与录包：
ros2 topic hz /vision/target_pose
ros2 service call /grasp/execute_pick std_srvs/srv/Trigger "{}"
ros2 run tf2_tools view_frames
ros2 bag record /vision/target_pose /vision/detection_meta /grasp/status -o ~/grasp_bag
```

---

## 四、进度总览（V1.0 交付达成）
- [x] **Stage 1**：需求基线、标准目录、Git 仓库与开机安全安检
- [x] **Stage 2**：RTX 5060 微调 YOLO + ONNX 导出对齐与三引擎测速
- [x] **Stage 3**：多线程实时视频流与 `Latest` 防卡顿压测（延迟降 16.5×）
- [x] **Stage 4**：9 点手眼标定（`0.732 mm`）+ `ArmInterface` 插槽与防撞软限位
- [x] **Stage 5**：行为树 + LLM 原子技能 + 三段路由 + 混沌故障自救与证据包
- [x] **Stage 6**：ROS 2 Jazzy 功能包（Topic / Service / TF2 / QoS / Launch + YAML）
- [x] **Stage 7**：40 轮自动 Benchmark 报表、两段戏 `.mp4` 演示视频、完整交付报告与简历面试包
