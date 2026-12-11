"""Stage 4 积木 2：机械臂统一插槽（ArmInterface）+ 工作空间安全防撞闸门 + 模拟臂 SimArm。

设计亮点（面试必讲的工程解耦！）：
1. ArmInterface(Protocol) 规定了所有机械臂的统一插槽：home / move_to / grasp / release；
   - V1.0 电脑版插【SimArm（模拟臂）】；
   - V1.5 实验室真机只需写一个 30 行的【RealArm】换进插槽，前面 95% 业务代码一行不用改！
2. SafeArmWrapper（保命防撞闸门）：
   - 任何指令下发到机械臂之前，必须先过工作空间软限位检查（x/y/z 必须在 sim_v1.yaml 安全盒子里），
     防止 AI 算错坐标导致真机机械臂一头撞砸实验台！
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.config_loader import load_and_validate_config
from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
from src.onnx_detector import OnnxWorkpieceDetector

ROOT = Path(__file__).resolve().parent.parent


class WorkspaceLimitError(ValueError):
    """目标坐标超出机械臂安全工作空间时抛出的专属安全异常！"""


class ArmInterface(Protocol):
    """统一机械臂插槽：未来实验室真机 RealArm 只要实现这 4 个方法就能无缝接入！"""

    def home(self) -> None: ...
    def move_to(self, x_m: float, y_m: float, z_m: float) -> None: ...
    def grasp(self) -> bool: ...
    def release(self) -> None: ...


@dataclass
class ArmState:
    x_m: float = 0.20
    y_m: float = 0.00
    z_m: float = 0.25
    gripper_closed: bool = False


class SimArm:
    """V1.0 电脑模拟六轴机械臂：忠实记录末端位置、夹爪状态与运动轨迹。"""

    def __init__(self, speed_ratio: float = 0.30) -> None:
        self.speed_ratio = speed_ratio
        self.state = ArmState()
        self.trajectory: list[tuple[float, float, float, str]] = [(0.20, 0.0, 0.25, "init")]

    def home(self) -> None:
        self.state.x_m, self.state.y_m, self.state.z_m = 0.20, 0.00, 0.25
        self.state.gripper_closed = False
        self.trajectory.append((0.20, 0.0, 0.25, "home"))

    def move_to(self, x_m: float, y_m: float, z_m: float) -> None:
        self.state.x_m, self.state.y_m, self.state.z_m = float(x_m), float(y_m), float(z_m)
        self.trajectory.append((self.state.x_m, self.state.y_m, self.state.z_m, "move"))

    def grasp(self) -> bool:
        self.state.gripper_closed = True
        self.trajectory.append((self.state.x_m, self.state.y_m, self.state.z_m, "grasp"))
        return True

    def release(self) -> None:
        self.state.gripper_closed = False
        self.trajectory.append((self.state.x_m, self.state.y_m, self.state.z_m, "release"))


class SafeArmWrapper:
    """机械臂保命外衣：所有移动指令必须先通过工作空间软限位检查！"""

    def __init__(self, arm: ArmInterface, bounds_m: dict[str, float]) -> None:
        self.arm = arm
        self.bounds = bounds_m

    def _check_workspace_safety(self, x_m: float, y_m: float, z_m: float) -> None:
        """检查目标坐标 (x_m, y_m, z_m) 是否安全，超界立刻抛出 WorkspaceLimitError！"""
        b = self.bounds
        # ======================================================================
        # 【王同学动手区】：把下面这行 raise NotImplementedError 删掉，
        # 亲手补上 3 行“防撞桌 + 防超臂展”安全检查代码！
        #
        # 可用边界变量（来自 configs/sim_v1.yaml 的 workspace_bounds_m）：
        #   b["x_min_m"], b["x_max_m"]
        #   b["y_min_m"], b["y_max_m"]
        #   b["z_min_m"], b["z_max_m"]
        #
        # 写法参考（照着写这 3 行，保持和本行同样 8 个空格缩进！）：
        #   if not (b["x_min_m"] <= x_m <= b["x_max_m"]):
        #       raise WorkspaceLimitError(f"[安全急停] X坐标 {x_m:.3f}m 超出安全范围 [{b['x_min_m']}, {b['x_max_m']}]！")
        #   if not (b["y_min_m"] <= y_m <= b["y_max_m"]):
        #       raise WorkspaceLimitError(f"[安全急停] Y坐标 {y_m:.3f}m 超出安全范围 [{b['y_min_m']}, {b['y_max_m']}]！")
        #   if not (b["z_min_m"] <= z_m <= b["z_max_m"]):
        #       raise WorkspaceLimitError(f"[安全急停] Z高度 {z_m:.3f}m 超出安全范围 [{b['z_min_m']}, {b['z_max_m']}]（防撞桌！）")
        # ======================================================================
        if not (b["x_min_m"] <= x_m <= b["x_max_m"]):
            raise WorkspaceLimitError(f"[安全急停] X坐标 {x_m:.3f}m 超出安全范围 [{b['x_min_m']}, {b['x_max_m']}]！")
        if not (b["y_min_m"] <= y_m <= b["y_max_m"]):
            raise WorkspaceLimitError(f"[安全急停] Y坐标 {y_m:.3f}m 超出安全范围 [{b['y_min_m']}, {b['y_max_m']}]！")
        if not (b["z_min_m"] <= z_m <= b["z_max_m"]):
            raise WorkspaceLimitError(f"[安全急停] Z高度 {z_m:.3f}m 超出安全范围 [{b['z_min_m']}, {b['z_max_m']}]（防撞桌！）")
    def home(self) -> None:
        self.arm.home()

    def move_to(self, x_m: float, y_m: float, z_m: float) -> None:
        self._check_workspace_safety(x_m, y_m, z_m)
        self.arm.move_to(x_m, y_m, z_m)

    def grasp(self) -> bool:
        return self.arm.grasp()

    def release(self) -> None:
        self.arm.release()


def run_stage4_visual_grasp_demo() -> None:
    """串通 Stage 2(ONNX检测) + Stage 4(手眼标定 + 安全限位 + SimArm)，画出俯视坐标映射图！"""
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    calib, stats = build_default_sim_calibration()
    detector = OnnxWorkpieceDetector(
        onnx_path=ROOT / cfg["detector"]["weights_path"],
        input_size=int(cfg["detector"]["input_size_px"]),
        conf_thresh=float(cfg["detector"]["conf_threshold"]),
        iou_thresh=float(cfg["detector"]["iou_threshold"]),
    )

    sample_img = ROOT / "data" / "desktop_objects" / "images" / "val" / "val_0001.jpg"
    img_bgr = cv2.imread(str(sample_img))
    res = detector.detect(img_bgr)

    sim_arm = SimArm(speed_ratio=float(cfg["arm"]["speed_ratio"]))
    safe_arm = SafeArmWrapper(sim_arm, cfg["arm"]["workspace_bounds_m"])
    safe_arm.home()

    mapped_targets: list[tuple[str, float, float, float, float]] = []
    print(f"\n📷 对验证图 {sample_img.name} 执行【ONNX 检测 -> 手眼标定 -> 安全抓取】串联演示：")
    for det in res.detections:
        u, v = det.center_uv
        rx, ry, rz = calib.pixel_to_robot(u, v)
        mapped_targets.append((det.class_name, det.conf, rx, ry, rz))
        print(f"   • 识别到 {det.class_name:14s} (conf={det.conf:.2f}) | 像素({u:5.1f},{v:5.1f}) -> 机械臂坐标(x={rx:.3f}m, y={ry:+.3f}m, z={rz:.3f}m)")

    # 驱动模拟机械臂抓取置信度最高的目标并放到左侧放置区 (0.22, -0.18, 0.06)
    if mapped_targets:
        best = max(mapped_targets, key=lambda t: t[1])
        name, conf, tx, ty, tz = best
        print(f"\n🤖 选定最高置信目标【{name} ({conf:.2f})】执行安全抓放动作：")
        safe_arm.move_to(tx, ty, tz + 0.10)  # 预抓取悬停（目标上方 10cm）
        safe_arm.move_to(tx, ty, tz)         # 下降到抓取高度
        safe_arm.grasp()                     # 闭合夹爪
        safe_arm.move_to(tx, ty, tz + 0.12)  # 抬起防刮擦
        safe_arm.move_to(0.22, -0.18, 0.12)  # 移到分拣放置区上方
        safe_arm.move_to(0.22, -0.18, 0.05)  # 轻放
        safe_arm.release()                   # 松开夹爪
        safe_arm.home()                      # 回到安全待命位
        print(f"✅ 模拟机械臂已完成全部 8 步抓放轨迹并安全归位！（全程通过工作空间软限位检验）")

    # 画出左右对比图：左图相机像素检测 + 右图机械臂底座物理坐标系与轨迹
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    for det in res.detections:
        x1, y1, x2, y2 = map(int, det.box_xyxy)
        u, v = map(int, det.center_uv)
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (16, 185, 129), 2)
        cv2.circle(img_rgb, (u, v), 5, (239, 68, 68), -1)
        cv2.putText(img_rgb, f"{det.class_name} ({u},{v})", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 2)
    ax1.imshow(img_rgb)
    ax1.axis("off")
    ax1.set_title("① 相机视角：ONNX 识别出的像素坐标 (u, v)", fontsize=11.8, fontweight="bold", color="#0F172A", pad=8)

    ax2.set_facecolor("#FFFFFF")
    b = cfg["arm"]["workspace_bounds_m"]
    # 画安全活动绿框（俯视：横轴 Y 左右，纵轴 X 前后）
    rect_y = [b["y_min_m"], b["y_max_m"], b["y_max_m"], b["y_min_m"], b["y_min_m"]]
    rect_x = [b["x_min_m"], b["x_min_m"], b["x_max_m"], b["x_max_m"], b["x_min_m"]]
    ax2.plot(rect_y, rect_x, "--", color="#059669", lw=2.2, label="安全工作空间软限位盒 (sim_v1.yaml)")

    # 画底座原点 + 所有映射后的工件 + 机械臂轨迹
    ax2.scatter([0.0], [0.0], c="#0F172A", s=110, marker="^", zorder=5, label="机械臂底座原点 (0, 0)")
    for name, conf, rx, ry, rz in mapped_targets:
        ax2.scatter([ry], [rx], s=95, c="#EF4444", zorder=5)
        ax2.text(ry + 0.01, rx + 0.008, f"{name}\n({rx:.2f},{ry:+.2f})m", fontsize=8.2, color="#991B1B")

    traj_y = [p[1] for p in sim_arm.trajectory]
    traj_x = [p[0] for p in sim_arm.trajectory]
    ax2.plot(traj_y, traj_x, "-o", color="#2563EB", lw=2.0, ms=4.5, alpha=0.85, label="SimArm 抓放运动轨迹")
    ax2.set_xlabel("机械臂底座 Y 轴（左右，单位：米）", fontsize=9.8)
    ax2.set_ylabel("机械臂底座 X 轴（前后，单位：米）", fontsize=9.8)
    ax2.set_xlim(-0.30, 0.30)
    ax2.set_ylim(-0.03, 0.50)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#F8FAFC")
    ax2.set_title(
        f"② 机械臂底座视角：标定换算坐标 (x, y) 与安全轨迹\n（标定平均误差 = {stats['mean_error_mm']} mm < 5.0 mm 达标！）",
        fontsize=11.0, fontweight="bold", color="#0F172A", pad=8,
    )

    fig.suptitle("Stage 4 实测验收图（REQ-04）：像素 (u,v) -> 底座 (x,y,z) 标定换算与安全软限位抓放",
                 fontsize=13.8, fontweight="bold", color="#0F172A", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = ROOT / "outputs" / "stage4_calib_and_arm.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Stage 4 验收图已保存：{out_png}")


if __name__ == "__main__":
    run_stage4_visual_grasp_demo()
