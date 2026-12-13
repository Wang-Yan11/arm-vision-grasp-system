# 旗舰项目 1：需求规格与验收基线（V2.0）

> **项目名称**：面向六轴桌面机械臂的视觉感知与容错抓取闭环系统  
> **当前基线版本**：`V2.0`（真实桌面实拍视觉感知 + Gazebo Harmonic 3D 物理机械臂闭环；保留 `ArmInterface` 插槽，无缝对接实验室 6-DOF CAN/FOC 真机）

---

## 一、核心工程目标
打造一套**双域验证（真实桌面数据集 + Gazebo Harmonic 3D 物理引擎）、全链路可复现、具备真实容错自救与安全硬红线**的六轴机械臂视觉抓取闭环系统：
**中文多步指令/键盘控制 → ONNX 高速感知与 2D 抓取偏航角估计 → 9 点眼在手外标定 → 6-DOF 逆运动学与五次多项式规划 → 标准行为树与物理抬升自救 → ROS 2 Jazzy Action 统一调度**。

---

## 二、核心需求追踪表（REQ-01 ~ REQ-06）

| 需求 ID | 对应模块 | 具体工程要求 | 量化验收标准 | V2.0 实测状态 |
| :--- | :--- | :--- | :--- | :--- |
| **REQ-01** | 配置与安全 | 统一 YAML 配置，开机拦截负桌面高度、超限重试与乱序阈值 | 非法参数 100% 启动即拦截；全部 YAML 字段真实生效 | 已通过 (`test_config_loader.py`) |
| **REQ-02** | 实拍训练与 ONNX 对齐 | 手机实拍 4 类日常物体（清洗去重 + 半自动预标 + 分组防泄露），导出轻量 ONNX | 真实集 `mAP@50 >= 90%`；PyTorch vs ONNX 对齐 `< 2.0 px` | 已通过 (`mAP@50=96.6%`, 对齐 `0.016 px`) |
| **REQ-03** | 多线程实时流 | 支持模拟流与 `cv2.VideoCapture` 实拍流，`LatestFrameSlot` 主动丢旧保新 | 过载下 Latest 帧龄 P95 稳定不发散且远低于 FIFO | 已通过 (`78.6 ms` vs `806.9 ms`, 降 `10.3×`) |
| **REQ-04** | 标定、6-DOF IK 与软限位 | 9 点单应性标定 + 6-DOF FK/IK + 五次多项式 + 2D OBB `yaw` + 软限位 | 标定 `< 5 mm`；IK `< 0.5 mm`；越界坐标 100% 急停 | 已通过 (`0.732 mm` / `0.0000 mm`) |
| **REQ-05** | 真实行为树与中文编排 | `Timeout/Retry/Sequence/Fallback + Blackboard` + 置信度三段路由 + `SKILL_REGISTRY` 校验 | 滑落自救成功率显著高于首次；黑屏/眩光安全降级并存证 | 已通过 (`SIL 60%→80%`, `Gazebo 66.7%→75%`) |
| **REQ-06** | ROS 2 Jazzy + Gazebo 3D | 自定义 `PickAndPlace.action` + 1:1 6-DOF URDF + 实拍木纹桌面与数字孪生 4 件套 | VMware 真跑通，产出 TF2 树 PDF、节点/频率与多轮物理 Benchmark | 已通过 (12 轮物理抓取 + 完整证据包) |

---

## 三、软硬件基线（V2.0）
- **训练与离线验证主机**：Windows 11 + `NVIDIA RTX 5060 Laptop GPU`（PyTorch 2.11 + CUDA 12.8 + ONNX Runtime CPU）
- **ROS 2 & 3D 物理仿真主机**：VMware Ubuntu 24.04（6 核 / 16 GB RAM）+ `ROS 2 Jazzy` + `Gazebo Harmonic`
- **视觉方案**：眼在手外固定俯拍（Eye-to-Hand），支持笔记本实测摄像头、实拍手机视频及 Gazebo 3D 俯拍相机
- **执行器接口**：统一 `ArmInterface` 抽象协议（`SimArm` 6-DOF 软件在环 / `Gazebo Harmonic` 3D 物理臂 / 预留实验室六轴 CAN/FOC 真机）
