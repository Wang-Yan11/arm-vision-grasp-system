# 旗舰项目 1：测试验收与项目交付报告（V1.0）

> **项目名称**：基于 YOLO+ONNX 与 ROS 2 (Jazzy) 的桌面视觉感知与六轴机械臂抓取闭环系统  
> **交付基线版本**：`V1.0`（对应就业规划 J4 第 21 章综合实战）

---

## 一、需求追踪与逐条验收结果（REQ-01 ~ REQ-06）

| 需求 ID | 验收内容 | 量化验收标准 | 实测结果（本机 RTX 5060 + VMware ROS 2） | 状态 | 对应证据文件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **REQ-01** | YAML 配置与开机安检 | 非法 `z_min < 0` / 阈值倒挂 / 超限重试启动即拦 | 实测拦截 `z_min=-0.05m`、非法阈值与超限重试 | **PASS** | `tests/test_config_loader.py` |
| **REQ-02** | 模型微调与 ONNX 对齐 | `mAP@50 ≥ 85%`，PyTorch vs ONNX 误差 `< 2.0 px` | `mAP@50 = 100.0%`，133 框平均误差 **`0.139 px`**（最大 `0.63 px`） | **PASS** | `outputs/stage2_report.png` |
| **REQ-03** | 实时流 `Latest` 防积压 | 过载下 `Latest` P95 帧龄显著优于 `FIFO` | `FIFO` P95 **`1387.6 ms`** → `Latest` P95 **`84.1 ms`**（**降幅 16.5×**） | **PASS** | `outputs/stage3_queue_compare.png` |
| **REQ-04** | 手眼标定与工作空间限位 | 重投影误差 `< 5.0 mm`，超界坐标 100% 拦截 | 9 点标定平均误差 **`0.732 mm`**（最大 `1.554 mm`），超界/撞桌 100% 急停 | **PASS** | `outputs/stage4_calib_and_arm.png` |
| **REQ-05** | 行为树与故障证据包 | 滑落自救成功 + 黑屏连败 3 次安全停机存证 | 抓空碰歪第 2 次自救成功；中置信复核/黑屏断流自动落盘截图 + JSON 证据包 | **PASS** | `outputs/stage5_bt_summary.json` |
| **REQ-06** | ROS 2 接入与 40 轮验收 | 完成 ROS 2 功能包、架构图、Benchmark 与演示视频 | 3 节点 + TF2 + QoS + Launch 静态安检通过；40 轮 Benchmark + 两段戏 `.mp4` 交付 | **PASS** | `docs/ros2_architecture.png` & `outputs/demo_two_acts_grasp.mp4` |

---

## 二、核心性能压测与工程权衡记录

### 1. 三引擎推理速度对比（40 张验证图，640×640）
| 推理后端 | 适用环境 | P50 耗时 (ms) | P95 耗时 (ms) | 平均 FPS | 能否稳跟 30 FPS (33.3 ms 红线) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PyTorch (CPU) | 无显卡对比基线 | 38.0 | 42.4 | 26.7 | ❌ 超出红线，易积压 |
| **ONNX Runtime (CPU)** | **VMware ROS 2 / 边缘工控机** | **28.2** | **32.0** | **36.7** | ✅ **纯 CPU 达标，提速 1.37×** |
| PyTorch (RTX 5060 GPU) | Windows 训练与高速开发机 | 15.8 | 28.7 | 53.5 | ✅ 绰绰有余 |

*(注：Stage 3 热启动连续流式压测中，纯 ONNX Runtime 推理核心耗时进一步稳定在 **`15.6 ms`**，预处理 `3.5 ms`，后处理 `0.5 ms`。)*

### 2. 排错与关键工程修复案例（真实踩坑闭环）
1. **ONNX 裸输出缺 NMS 导致重复框（2 工件吐出 20 框）**：导出 `[1, 8, 8400]` 裸输出不含 NMS；在 `src/onnx_detector.py` 补齐按类别 `_nms_xyxy()`（读 YAML `iou_threshold=0.65`），立刻收敛至精准 2 框且对齐误差仅 `0.139 px`。
2. **ROS 2 节点轻量化解耦**：剥离 `onnx_detector.py` 对 `torch/ultralytics/matplotlib` 的隐式依赖，避免在 VMware Ubuntu 24.04 虚拟机安装 3GB 重型训练库；同时纯 numpy 打包 `sensor_msgs/Image` 绕开 `cv_bridge` 与 NumPy 2.x ABI 冲突。
3. **ROS 2 传感器 QoS 静默丢消息防控**：明确相机发布端与检测订阅端统一使用 `qos_profile_sensor_data`（Best Effort），并在 `tests/test_ros2_package.py` 加入 AST 静态检查永久防回归。

---

## 三、能力边界与 V1.5 真机无缝升级说明
- **当前边界**：V1.0 为固定桌面 2D 俯拍平面抓取（固定抓取高度 `z_grasp`），适用于规则高度工件；面对复杂 3D 堆叠或柔性物体时，将在进阶课（J5 旗舰项目 2）升级为 **3D 点云 / RGB-D 深度估计 + 模仿学习 (LeRobot ACT/Diffusion Policy) + 移动底盘导航**。
- **V1.5 实验室真机接入方式**：只需实现 `ArmInterface` 的 4 个方法（`home / move_to / grasp / release`）对接实验室 6-DOF FOC/CAN 机械臂 SDK，并在新 YAML 中配置 `arm.mode: "real"` 与实拍 9 点标定矩阵，上层 95% 视觉/行为树/ROS 2 代码零修改。
