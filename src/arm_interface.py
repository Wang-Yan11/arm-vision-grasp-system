"""V2.0 机械臂统一接口插槽（ArmInterface）+ 工作空间安全软限位 + 6-DOF 运动学模拟臂。

架构特性：
1. ArmInterface(Protocol) 规定统一控制接口：home / move_to(x, y, z, yaw_rad) / grasp / release；
   - 支持纯 Python 6-DOF 运动学仿真臂 (SimArm)、Gazebo 物理仿真臂 (GazeboArm)、实验室真机臂 (RealArm) 无缝切换；
2. SafeArmWrapper 强制执行工作空间软限位检查（防止撞桌或超臂展）；
3. SimArm 内部实时调用 Kinematics6DOF 正/逆运动学求解 6 个关节角并生成五次多项式平滑轨迹。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.config_loader import load_and_validate_config
from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
from src.kinematics_6dof import IKNoSolutionError, Kinematics6DOF, generate_quintic_trajectory
from src.onnx_detector import OnnxWorkpieceDetector

ROOT = Path(__file__).resolve().parent.parent


class WorkspaceLimitError(ValueError):
    """目标坐标超出机械臂安全工作空间时抛出的专属安全异常。"""


class ArmInterface(Protocol):
    """统一机械臂插槽：模拟臂、Gazebo 仿真臂、实验室真机臂共享同一调用契约。"""

    def home(self) -> None: ...
    def move_to(self, x_m: float, y_m: float, z_m: float, yaw_rad: float = 0.0) -> None: ...
    def grasp(self) -> bool: ...
    def release(self) -> None: ...


@dataclass
class ArmState:
    x_m: float = 0.22
    y_m: float = 0.00
    z_m: float = 0.26
    yaw_rad: float = 0.0
    gripper_closed: bool = False
    joint_angles_rad: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))


class SimArm:
    """带真实 6-DOF 正逆运动学（IK）与五次多项式轨迹插值的软件在环（SIL）模拟臂。"""

    def __init__(self, speed_ratio: float = 0.30, kinematics: Kinematics6DOF | None = None) -> None:
        self.speed_ratio = speed_ratio
        self.kinematics = kinematics or Kinematics6DOF()
        self.state = ArmState()
        self.trajectory: list[tuple[float, float, float, str]] = []
        self.joint_history: list[np.ndarray] = []
        self.home()

    def home(self) -> None:
        ik = self.kinematics.inverse_kinematics(0.22, 0.0, 0.26, grasp_yaw_rad=0.0)
        self.state.x_m, self.state.y_m, self.state.z_m = 0.22, 0.0, 0.26
        self.state.yaw_rad = 0.0
        self.state.gripper_closed = False
        self.state.joint_angles_rad = ik.joint_angles_rad.copy()
        self.trajectory.append((0.22, 0.0, 0.26, "home"))
        self.joint_history.append(ik.joint_angles_rad.copy())

    def move_to(self, x_m: float, y_m: float, z_m: float, yaw_rad: float = 0.0) -> None:
        ik = self.kinematics.inverse_kinematics(x_m, y_m, z_m, grasp_yaw_rad=yaw_rad)
        duration = max(0.4, 0.6 / max(self.speed_ratio, 0.1))
        _, traj_q = generate_quintic_trajectory(self.state.joint_angles_rad, ik.joint_angles_rad, duration_s=duration, dt=0.1)
        for q_step in traj_q[1:]:
            self.joint_history.append(q_step.copy())

        self.state.x_m, self.state.y_m, self.state.z_m = float(x_m), float(y_m), float(z_m)
        self.state.yaw_rad = float(yaw_rad)
        self.state.joint_angles_rad = ik.joint_angles_rad.copy()
        self.trajectory.append((self.state.x_m, self.state.y_m, self.state.z_m, "move"))

    def grasp(self) -> bool:
        self.state.gripper_closed = True
        self.trajectory.append((self.state.x_m, self.state.y_m, self.state.z_m, "grasp"))
        return True

    def release(self) -> None:
        self.state.gripper_closed = False
        self.trajectory.append((self.state.x_m, self.state.y_m, self.state.z_m, "release"))


class SafeArmWrapper:
    """工作空间软限位防护层：任何移动指令下发前必须通过安全盒校验。"""

    def __init__(self, arm: ArmInterface, bounds_m: dict[str, float]) -> None:
        self.arm = arm
        self.bounds = bounds_m

    def _check_workspace_safety(self, x_m: float, y_m: float, z_m: float) -> None:
        b = self.bounds
        if not (b["x_min_m"] <= x_m <= b["x_max_m"]):
            raise WorkspaceLimitError(f"[安全急停] X坐标 {x_m:.3f}m 超出安全范围 [{b['x_min_m']}, {b['x_max_m']}]")
        if not (b["y_min_m"] <= y_m <= b["y_max_m"]):
            raise WorkspaceLimitError(f"[安全急停] Y坐标 {y_m:.3f}m 超出安全范围 [{b['y_min_m']}, {b['y_max_m']}]")
        if not (b["z_min_m"] <= z_m <= b["z_max_m"]):
            raise WorkspaceLimitError(f"[安全急停] Z高度 {z_m:.3f}m 超出安全范围 [{b['z_min_m']}, {b['z_max_m']}]（防撞桌保护）")

    def home(self) -> None:
        self.arm.home()

    def move_to(self, x_m: float, y_m: float, z_m: float, yaw_rad: float = 0.0) -> None:
        self._check_workspace_safety(x_m, y_m, z_m)
        self.arm.move_to(x_m, y_m, z_m, yaw_rad=yaw_rad)

    def grasp(self) -> bool:
        return self.arm.grasp()

    def release(self) -> None:
        self.arm.release()


def run_stage4_visual_grasp_demo() -> None:
    """端到端验证：ONNX 检测 -> 9 点手眼标定 -> 6-DOF IK 与软限位抓放。"""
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
    for det in res.detections:
        u, v = det.center_uv
        rx, ry, rz = calib.pixel_to_robot(u, v)
        mapped_targets.append((det.class_name, det.conf, rx, ry, rz))

    if mapped_targets:
        best = max(mapped_targets, key=lambda t: t[1])
        _, _, tx, ty, tz = best
        safe_arm.move_to(tx, ty, tz + 0.10, yaw_rad=math.radians(30.0))
        safe_arm.move_to(tx, ty, tz, yaw_rad=math.radians(30.0))
        safe_arm.grasp()
        safe_arm.move_to(tx, ty, tz + 0.12, yaw_rad=math.radians(30.0))
        safe_arm.move_to(0.22, -0.18, 0.12, yaw_rad=0.0)
        safe_arm.move_to(0.22, -0.18, 0.05, yaw_rad=0.0)
        safe_arm.release()
        safe_arm.home()
        print(
            f"✅ 6-DOF IK 抓放验证完成！总轨迹插值点数={len(sim_arm.joint_history)} | "
            f"标定平均误差={stats['mean_error_mm']} mm"
        )


if __name__ == "__main__":
    run_stage4_visual_grasp_demo()
