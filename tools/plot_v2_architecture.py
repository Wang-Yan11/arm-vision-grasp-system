"""生成 V2.0 全链路系统与 ROS 2 Jazzy + Gazebo Harmonic 3D 架构图（同时更新 docs/v2_system_architecture.png 与 docs/ros2_architecture.png）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent


def _box(ax, x, y, w, h, title, body, fc, ec, title_col="#FFFFFF", body_col="#0F172A", body_fs=8.5, title_fs=10.0):
    # Main rounded card
    card = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014", facecolor=fc, edgecolor=ec, linewidth=1.9, zorder=2
    )
    ax.add_patch(card)
    # Header bar
    hh = min(0.044, h * 0.33)
    hdr = patches.FancyBboxPatch(
        (x, y + h - hh), w, hh, boxstyle="round,pad=0.008,rounding_size=0.012", facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=3
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col, zorder=4)
    ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center", fontsize=body_fs, color=body_col, linespacing=1.38, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", col="#334155", style="-|>", lpos=None):
    arr = patches.FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=f"{style},head_length=7.5,head_width=4.2",
        color=col,
        linewidth=2.0,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = lpos if lpos is not None else ((x1 + x2) / 2, (y1 + y2) / 2 + 0.018)
        ax.text(
            lx, ly, label, ha="center", va="center", fontsize=7.9, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.85), zorder=7,
        )


def _polyline_arrow(ax, pts, label="", col="#334155", lpos=None):
    """Draw a clean orthogonal polyline ending with a crisp arrowhead and zero curved collisions."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    # Draw segments up to second-to-last point + straight segment to penultimate
    ax.plot(
        [p[0] for p in pts[:-1]],
        [p[1] for p in pts[:-1]],
        color=col,
        linewidth=2.0,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )
    # Final arrow segment
    arr = patches.FancyArrowPatch(
        pts[-2],
        pts[-1],
        arrowstyle="-|>,head_length=7.5,head_width=4.2",
        color=col,
        linewidth=2.0,
        zorder=5,
    )
    ax.add_patch(arr)
    if label and lpos is not None:
        ax.text(
            lpos[0], lpos[1], label, ha="center", va="center", fontsize=7.9, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.85), zorder=7,
        )


def draw_v2_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(16.0, 9.0), dpi=200)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title banner
    ax.text(
        0.50, 0.964,
        "V2.0 面向六轴桌面机械臂的视觉感知与容错抓取闭环系统架构",
        ha="center", va="center", fontsize=16.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.50, 0.927,
        "真实桌面实拍视觉域 (113张, mAP@50=96.6%, ONNX 0.016px)  ×  ROS 2 Jazzy + Gazebo Harmonic 3D 物理执行域 (6-DOF FK/IK + 标准行为树)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    # Layer 1 (Top): Human Interaction & Planning Layer
    l1 = patches.FancyBboxPatch((0.048, 0.742), 0.916, 0.154, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.4, linestyle="--", zorder=1)
    ax.add_patch(l1)
    ax.text(0.062, 0.884, "① 交互与任务编排层 (Interaction & Task Planning)", fontsize=9.6, fontweight="bold", color="#1D4ED8")

    _box(ax, 0.064, 0.756, 0.250, 0.110,
         "中文自然语言 / 键盘操控",
         "nl_command_node: 并列多目标中文指令\nkeyboard_arm_teleop: 实时点动 / 一键抓取",
         "#FFFFFF", "#2563EB")
    _box(ax, 0.382, 0.756, 0.262, 0.110,
         "TaskCommandPlanner 任务编排器",
         "动态校验 SKILL_REGISTRY 原子技能库\n支持 LLM API (DeepSeek/Qwen) + 本地解析回退",
         "#FFFFFF", "#1D4ED8")
    _box(ax, 0.712, 0.756, 0.236, 0.110,
         "ROS 2 自定义 Action 接口",
         "/grasp/pick_and_place (PickAndPlace.action)\n实时进度 Feedback + 随时安全 Cancel 中止",
         "#FFFFFF", "#0284C7")

    _arrow(ax, 0.322, 0.811, 0.374, 0.811, "中文指令", "#2563EB", lpos=(0.348, 0.835))
    _arrow(ax, 0.652, 0.811, 0.704, 0.811, "多步目标", "#1D4ED8", lpos=(0.678, 0.835))

    # Layer 2 (Middle-Left): Perception & Calibration Layer
    l2 = patches.FancyBboxPatch((0.048, 0.358), 0.418, 0.334, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=1.4, linestyle="--", zorder=1)
    ax.add_patch(l2)
    ax.text(0.062, 0.679, "② 视觉感知与手眼标定层 (Perception & Calibration)", fontsize=9.5, fontweight="bold", color="#047857")

    _box(ax, 0.064, 0.534, 0.178, 0.122,
         "俯拍图像流 & 最新帧槽",
         "BestEffort QoS 订阅相机\nLatestFrameSlot 丢旧保新\n帧龄 P95 降 10.3x (78.6ms)",
         "#FFFFFF", "#059669", body_fs=8.1)
    _box(ax, 0.272, 0.534, 0.178, 0.122,
         "轻量 ONNX Runtime 推理",
         "零 PyTorch / Ultralytics 依赖\n实拍 4 类 mAP@50=96.6%\n对齐 0.016px | CPU ~30ms",
         "#FFFFFF", "#047857", body_fs=8.1)
    _box(ax, 0.064, 0.372, 0.178, 0.112,
         "2D 抓取偏航角估计 (OBB)",
         "前景色彩距离分割 + minAreaRect\n计算夹爪垂直短边夹持角 yaw",
         "#FFFFFF", "#0D9488", body_fs=8.0)
    _box(ax, 0.272, 0.372, 0.178, 0.112,
         "9 点单应性手眼标定",
         "像素 (u, v) -> 底座 (x, y, z)\n重投影均值 0.732mm (<5mm)\n发布 /vision/all_detections",
         "#FFFFFF", "#0F766E", body_fs=8.0)

    _arrow(ax, 0.250, 0.595, 0.264, 0.595, "", "#059669")
    # Clean orthogonal Z-connector from ONNX bottom -> OBB top inside empty gap y=0.508
    _polyline_arrow(
        ax,
        [(0.361, 0.526), (0.361, 0.508), (0.153, 0.508), (0.153, 0.492)],
        label="检测框", col="#047857", lpos=(0.257, 0.508),
    )
    _arrow(ax, 0.250, 0.428, 0.264, 0.428, "yaw", "#0D9488", lpos=(0.257, 0.452))

    # Layer 3 (Middle-Right): Decision, BT & 6-DOF Kinematics Layer
    l3 = patches.FancyBboxPatch((0.546, 0.358), 0.418, 0.334, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor="#FFF7ED", edgecolor="#FDBA74", lw=1.4, linestyle="--", zorder=1)
    ax.add_patch(l3)
    ax.text(0.560, 0.679, "③ 行为树容错决策与 6-DOF 规划层 (BT & Kinematics)", fontsize=9.5, fontweight="bold", color="#C2410C")

    _box(ax, 0.562, 0.534, 0.180, 0.122,
         "标准行为树引擎 (BT)",
         "Timeout -> Retry(<=3) ->\nSequence + Fallback 自救\n夹爪宽度防滑 + 视觉入框复验",
         "#FFFFFF", "#EA580C", body_fs=8.1)
    _box(ax, 0.768, 0.534, 0.180, 0.122,
         "SafeArmWrapper 安全红线",
         "YAML 开机安检 + 软限位\nX/Y/Z 越界与撞桌 100% 急停\n异常自动落盘现场证据包",
         "#FFFFFF", "#DC2626", body_fs=8.1)
    _box(ax, 0.562, 0.372, 0.386, 0.112,
         "Kinematics6DOF 正逆运动学 & 五次多项式轨迹规划",
         "URDF 1:1 几何对齐 (d1=0.16, L2=0.34, L3=0.32, d_tool=0.12)\n"
         "肘部向上解析初值 + DLS 雅可比数值精修 (<0.5 mm 闭环精度)\n"
         "五次多项式插值 (50 Hz 零启停冲击) + 关节角闭环到位收敛确认",
         "#FFFFFF", "#D97706", body_fs=7.8, title_fs=9.4)

    # Action Goal: 1C bottom -> empty corridor y=0.717 -> center gutter right lane x=0.530 -> 3A left-top
    _polyline_arrow(
        ax,
        [(0.830, 0.748), (0.830, 0.717), (0.530, 0.717), (0.530, 0.638), (0.554, 0.638)],
        label="Action Goal", col="#0284C7", lpos=(0.685, 0.717),
    )
    # Calibration -> BT through center gutter left lane (x=0.492)
    _polyline_arrow(
        ax,
        [(0.458, 0.428), (0.492, 0.428), (0.492, 0.562), (0.554, 0.562)],
        label="(x,y,z,yaw)\n+ conf", col="#0F766E", lpos=(0.492, 0.492),
    )
    _arrow(ax, 0.750, 0.595, 0.760, 0.595, "", "#EA580C")
    _arrow(ax, 0.858, 0.526, 0.858, 0.492, "合法位姿", "#DC2626", lpos=(0.898, 0.509))

    # Layer 4 (Bottom): Gazebo 3D Physics (Left) <-> ros_gz_bridge Hub (Center) -> Hardware Slot (Right)
    l4 = patches.FancyBboxPatch((0.048, 0.032), 0.916, 0.258, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=1.4, linestyle="--", zorder=1)
    ax.add_patch(l4)
    ax.text(0.062, 0.277, "④ Gazebo Harmonic 3D 物理仿真引擎、ROS 2 Jazzy 桥接枢纽与真机硬件插槽", fontsize=9.6, fontweight="bold", color="#6D28D9")

    _box(ax, 0.064, 0.048, 0.326, 0.208,
         "Gazebo Harmonic 3D 物理仿真世界",
         "1:1 六轴机械臂 URDF + 力限幅高摩擦双指夹爪\n"
         "隐式速度约束位置控制 (消除腕部小惯量抖振)\n"
         "实拍原木书桌贴图 + 4 样数字孪生物体 (茶包/遥控器等)\n"
         "夹爪宽度反馈 + 俯拍视觉入框校验 (零真值泄露)\n"
         "12 轮随机物理测试: 抓起率 83.3% / 放稳率 75.0%",
         "#FFFFFF", "#6D28D9", body_fs=8.0)
    _box(ax, 0.436, 0.048, 0.264, 0.208,
         "ros_gz_bridge (20 路双向桥接枢纽)",
         "/clock, /joint_states (381.8 Hz 含双指宽度)\n"
         "/camera/color/image_raw & camera_info\n"
         "/arm/joint_1..6 & finger_l/r/cmd_pos\n"
         "/model/<obj>/pose (仅供独立评测裁判)\n"
         "robot_state_publisher 10 节点 TF2 树",
         "#FFFFFF", "#7C3AED", body_fs=8.0)
    _box(ax, 0.746, 0.048, 0.202, 0.208,
         "ArmInterface 硬件抽象插槽",
         "• Gazebo 3D 物理臂 (已闭环)\n"
         "• SimArm 6-DOF SIL (已闭环)\n"
         "• 实验室六轴 CAN/FOC 真机\n"
         "  (替换驱动 + 9 点标定无缝迁移)\n"
         "• 实拍摄像头 live_real_desk_demo",
         "#FFFFFF", "#4F46E5", body_fs=8.0)

    # Zero-crossing cross-layer routing:
    # 1) Gazebo <-> ros_gz_bridge (Ignition Transport)
    _arrow(ax, 0.398, 0.152, 0.428, 0.152, "", "#6D28D9", style="<|-|>")
    # 2) ros_gz_bridge -> Perception RGB stream via horizontal corridor y=0.324 -> outer left gutter x=0.022 -> 2A left
    _polyline_arrow(
        ax,
        [(0.464, 0.264), (0.464, 0.324), (0.022, 0.324), (0.022, 0.595), (0.056, 0.595)],
        label="RGB图像\n(BestEffort)", col="#059669", lpos=(0.240, 0.324),
    )
    # 3) ros_gz_bridge -> BT gripper finger width feedback straight up center gutter middle lane (x=0.514)
    _polyline_arrow(
        ax,
        [(0.514, 0.264), (0.514, 0.600), (0.554, 0.600)],
        label="夹爪宽度反馈\n(滑落触发重试)", col="#DC2626", lpos=(0.514, 0.324),
    )
    # 4) Kinematics6DOF -> ros_gz_bridge 8-joint commands straight down at x=0.640
    _arrow(
        ax, 0.640, 0.364, 0.640, 0.264,
        label="8路关节指令 (50 Hz)", col="#7C3AED", lpos=(0.640, 0.324),
    )
    # 5) ros_gz_bridge -> ArmInterface
    _arrow(ax, 0.708, 0.152, 0.738, 0.152, "统一协议", "#4F46E5", lpos=(0.723, 0.180))

    out_v2 = ROOT / "docs" / "v2_system_architecture.png"
    out_ros2 = ROOT / "docs" / "ros2_architecture.png"
    plt.savefig(out_v2, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(out_ros2, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ V2.0 系统与 ROS 2 架构图已保存：{out_v2} & {out_ros2}")
    return out_v2


if __name__ == "__main__":
    draw_v2_architecture()
