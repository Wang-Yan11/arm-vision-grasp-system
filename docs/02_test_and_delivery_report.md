# V2.0 测试验收与工程交付报告

- **项目名称**：面向六轴桌面机械臂的视觉感知与容错抓取闭环系统（V2.0）
- **开发与实测环境**：
  - 训练与离线验证：Windows 11 + NVIDIA GeForce RTX 5060 Laptop GPU（PyTorch 2.11+cu128）+ Python 3.12
  - 3D 物理仿真与中间件：VMware Ubuntu 24.04（6 核 / 16 GB RAM）+ ROS 2 Jazzy + Gazebo Harmonic
- **验收状态**：**全套 10 项自动化测试 + 真实手机实拍集微调评估 + Gazebo Harmonic 3D 12 轮随机物理 Benchmark + ROS 2 真运行证据全部完成**。

---

## 1. 全套自动化测试与离线安检清单（10 / 10 通过）

| 序号 | 测试脚本 | 覆盖目标与关键断言 | 实测结论 |
| :---: | :--- | :--- | :---: |
| 1 | `tests/test_config_loader.py` | 非法负桌面高度、超限重试次数与乱序路由阈值开机拦截 | PASS |
| 2 | `tests/test_onnx_alignment.py` | ONNX 结构检查 + PyTorch vs ONNX 对齐误差 `< 2.0 px`（实测 `0.139 px`） | PASS |
| 3 | `tests/test_realtime_stream.py` | `LatestFrameSlot` 主动丢旧帧 + 过载下 P95 帧龄 `78.6 ms << FIFO 806.9 ms` | PASS |
| 4 | `tests/test_calibration_and_arm.py` | 9 点手眼标定 `0.732 mm < 5.0 mm` + 撞桌/超臂展硬急停拦截 | PASS |
| 5 | `tests/test_kinematics_6dof.py` | 6-DOF 全工作空间 FK/IK 最大残差 `0.0000 mm < 0.5 mm` + 五次多项式起止零速 | PASS |
| 6 | `tests/test_v2_core.py` | OBB 抓取角 `< 8°` + 行为树 `Sequence/Fallback/Retry/Timeout` + 中文编排器 + `VideoCapture` + 标注导出 | PASS |
| 7 | `tests/test_behavior_tree.py` | 黄金路径 / 滑落第 2 次自救 / 真实光学眩光中置信人工复核 / 黑屏 3 次重试落盘证据包 | PASS |
| 8 | `tests/test_ros2_package.py` | ROS 2 包元数据 + 节点语法 + `qos_profile_sensor_data` 强制校验 | PASS |
| 9 | `tests/test_gazebo_phase2_offline.py` | 自定义 Action 接口包 + URDF/Kinematics 1:1 尺寸一致性 + 16 路桥接 + Gazebo 标定 + SDF 合法性 | PASS |
| 10 | `tests/test_benchmark_acceptance.py` | 40 轮 SIL 行为树 Benchmark + 逐帧真实推理驱动 `1080×480` 双屏演示视频校验 | PASS |

---

## 2. 真实手机实拍桌面数据集评估（彻底告别玩具合成集）

原始证据：`outputs/v2_real_desk_eval_summary.json`、`outputs/v2_real_desk_report.png`、`data/real_desk/curation_report.json`

### 2.1 数据工程闭环
- 手机实拍原始图片 **167 张**（4096×3072 / 3072×4096），覆盖单目标多姿态、多目标杂物干扰（纸巾卷/黑垫/黑盖/电池盒）、强阴影逆光、物体互相堆叠遮挡 4 类真实工况。
- 自动清洗脚本 `tools/clean_real_dataset.py` 剔除 5 张切边/手遮/极端糊片，对同秒连拍保留最清晰帧去除 **49 张重复图**，经 EXIF 自动转正并标准化至 1280px，最终保留 **113 张高多样性样本**。
- 采用 **Human-in-the-Loop 半自动标注**：人工精标 30 张均衡种子图 → RTX 5060 训练初代种子模型自动预标剩余 83 张 → 人工全量逐张审阅纠偏 → 按 **6 秒拍摄时间间隔分组切分**为 90 训练 / 23 验证（彻底杜绝同场景连拍跨集泄露）。

### 2.2 真实验证集逐类精度与 ONNX 部署对齐

| 类别 | Precision | Recall | mAP@50 | mAP@50-95 | 误差分析 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tea_pack`（茶包） | 97.1% | 100.0% | **100.0%** | **71.0%** | 边缘规整纹理清晰，表现最佳 |
| `earbud_case`（蓝牙耳机盒） | 96.1% | 100.0% | **100.0%** | **65.4%** | 金属光滑反光下仍保持满召回 |
| `spray_bottle`（透明喷雾瓶） | 100.0% | 96.7% | **100.0%** | **62.7%** | 躺放/站立双姿态透明材质识别稳健 |
| `remote_control`（空调遥控器） | 78.1% | 88.9% | **86.3%** | **52.1%** | 侧立窄边姿态与堆叠重度遮挡导致部分误检/框偏 |
| **Overall（4 类汇总）** | **92.9%** | **96.4%** | **96.6%** | **62.8%** | **PyTorch vs ONNX 对齐 `0.016 px`，CPU P50 `30.4~36.2 ms`** |

---

## 3. Gazebo Harmonic 3D 真实物理随机抓取 Benchmark（12 轮）

原始证据：`outputs/v2_gazebo_physics_benchmark.json`、`outputs/v2_gazebo_physics_report.png`

在贴合实拍木纹桌面的 Gazebo Harmonic 3D 物理世界中，每轮随机重置 4 类刚体工件的 XY 位置与偏航角，由真实 ROS 2 Action `/grasp/pick_and_place` 驱动 6-DOF 机械臂闭环抓放，并通过 Gazebo 原生 `PosePublisher` (`/model/<name>/pose`) 客观读取物理抬升高度与最终分拣落点误差：

- **物理成功抓起离桌率（`z >= 8.0 cm`）**：**`83.3%`（10 / 12）**
- **首次尝试物理放稳成功率**：**`66.7%`（8 / 12）**
- **加入行为树真实物理滑落自救后总成功率**：**`75.0%`（9 / 12，+8.3%）**
  - **经典真实自救实录（Episode 3，`green_bolt_box`）**：第 1 次抓握未夹稳 → Gazebo 高度传感器检测到物体未离桌 → 机械臂自动松爪退回 Home 重拍定位 → 第 2 次成功抬升至 `0.1652 m` 并以 **`0.8 mm` 落点误差**精准放入左侧分拣区！
- **成功放置平均落点误差**：**`14.6 mm`**（最小 `0.8 mm`，最大 `41.8 mm`）
- **逐物体成功率与真实失败归因**：
  - `red_block` (44×44×44 mm)：**3/3 (100%)**
  - `yellow_cap` (Ø42×32 mm)：**3/3 (100%)**
  - `blue_cylinder` (Ø44×48 mm)：**2/3 (66.7%)** — Episode 6 实际成功抓起至 `0.1669 m`，但圆柱体从 `z=0.055 m` 释放触桌后轻微倾倒滚偏至 `110.5 mm`（超出 `95 mm` 分拣垫判定阈值）；后续降低释放高度至 `0.032 m` 即可显著缓解。
  - `green_bolt_box` (56×36×36 mm)：**1/3 (33.3%)** — Episode 7 & 11 暴露出长宽比 `1.56:1` 的细长盒体在木纹背景上对 2D OBB 抓取偏航角极其敏感，若夹爪未严格垂直于长边，斜向闭合易顶推工件；系统在 3 次重试均测得 `z=0.018 m` 后安全归位并触发 `FAILED_ESCALATED_TO_HUMAN`，零盲目误判。

---

## 4. VMware ROS 2 Jazzy 真运行证据与开发期真实排错记录

原始证据目录：`outputs/ros2_vmware_evidence/`
- 完整 10 节点 TF2 坐标树：`frames_2026-12-13_19.40.42.pdf`（`world -> base_link -> link_1..6 -> gripper_base_link -> {ee_link, finger_left/right}` 与 `base_link -> camera_link`）
- 实时在线节点与 Action：`ros2_nodes.txt`（4 节点）、`ros2_actions.txt`（`/grasp/pick_and_place`）、`ros2_topics.txt`（26 话题）
- 实时频率实测：`/joint_states` **`381.8 Hz`**，端到端 `/vision/all_detections` **`1.9 Hz`**（VMware 6 核 CPU 与 Gazebo DART + Ogre2 并发运行，RTF 从优化前 `36.0%` 提升至 **`78%`**）。

### 开发与联调期真实定位并修复的 4 个核心工程问题
1. **Gazebo 腕部小惯量关节离散 PD 高频抖振（导致抓偏 18 mm）**：首次真抓取时观测到夹爪落于方块后方约 2 cm，读取 `/joint_states` 发现 `joint_4/5/6` 在 `2 ms` 步长下速度飙至 `±3.5 rad/s` 持续抖振（$d\cdot \Delta t / I \gg 1$），FK 反算误差 `dx=+18.1 mm, dz=+2.3 mm`。切换为 Gazebo Harmonic 隐式速度约束模式（`<use_velocity_commands>true</use_velocity_commands>`）并加入关节闭环到位确认后，一次精准夹起所有工件。
2. **手机竖屏实拍图 PyTorch vs ONNX 出现 16.57 px 假性不对齐**：排查发现 Ultralytics `predict()` 默认启用 `rect=True` 自动矩形补边（`480×640`），与固定 `[1,3,640,640]` ONNX 输入不一致；统一传 `rect=False` 后，对齐误差从 `16.572 px` 降至 **`0.016 px`**。
3. **时间分组切分无上限导致种子训练集被掏空**：初始 6 秒分组把 18/30 张种子图塞入验证集导致召回暴跌；加入 `max_val_allowed` 上限保护与俯拍旋转翻转增强后，种子模型 mAP@50 从 `0.308` 提升至 `1.000`。
4. **近底座角落 6-DOF 逆运动学肘关节超限**：测试 `(0.12, 0.05, 0.02)` 时算出 `q3=157.3°` 超出初始 `±150°` 限位；遍历工作区 27 顶点确定最大折叠角 `162.6°`，同步将运动学与 URDF 偏置肘部限位设为 `±165°`，消除全部工作空间死角。
