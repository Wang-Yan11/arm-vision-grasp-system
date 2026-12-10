# 基于 YOLO+ONNX 与 ROS 2 (Jazzy) 的桌面视觉感知与六轴机械臂抓取闭环系统

> **架构特点**：采用**“核心算法引擎 + 标准机械臂插槽（`SimArm`/`RealArm`）+ ROS 2 接入层”**解耦设计。  
> 先在单机完成 **V1.0 全闭环开发、ONNX 加速压测、故障自救与 ROS 2 Jazzy 联调**，再无缝插接实验室 6-DOF 机械臂升级至 **V1.5 真机版**。

## 目录结构（标准工程骨架）
```text
arm_vision_grasp_system/
├── configs/      # YAML 参数中心（版本号 + 单位 + 环境隔离，改参数不改代码）
├── docs/         # 需求规格书、架构图、实测验收报告
├── src/          # 核心积木（配置安检 / 视觉ONNX / 实时流 / 标定 / 行为树 / 机械臂插槽）
├── ros2_ws/      # ROS 2 Jazzy 节点功能包（Topic / Action / Launch / QoS / rosbag2）
├── tests/        # 自动化冒烟与回归测试
├── data/         # 桌面微调数据集与测试视频（Git 忽略大文件）
├── weights/      # 微调权重与导出的 ONNX 模型（Git 忽略大文件）
└── outputs/      # 压测曲线、故障证据包、Benchmark 报告与演示视频
```

## 当前进度
- [x] **Stage 1**：完成需求基线 (`docs/01_requirements.md`)、标准工程目录、Git 版本管理与配置安检模块 (`src/config_loader.py`)
- [x] **Stage 2**：RTX 5060 微调桌面 4 类工件 YOLO (`src/train_and_export.py`) + ONNX 导出精度对齐（误差 < 0.2 px）与三引擎速度压测
- [ ] **Stage 3**：多线程实时视频流引擎（`Latest` vs `FIFO` 队列延迟压测）
- [ ] **Stage 4**：手眼标定坐标换算 + 机械臂标准插槽与工作空间软限位
- [ ] **Stage 5**：行为树 + 原子技能库 + 置信度三段路由 + 混沌故障注入与证据包
- [ ] **Stage 6**：ROS 2 Jazzy 节点接入与 `rosbag2` 录包联调
- [ ] **Stage 7**：自动化 Benchmark 验收、测试报告与演示视频交付

## 快速验证（Stage 1）
```bash
python src/config_loader.py
python -m tests.test_config_loader
```
