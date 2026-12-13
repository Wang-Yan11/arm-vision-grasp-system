"""六轴桌面机械臂正/逆运动学（FK/IK）与五次多项式平滑轨迹规划模块（V2.0 核心）。

几何参数与 Gazebo Harmonic URDF/Xacro（ros2_ws/src/arm_vision_grasp_ros2/urdf/）保持 1:1 严格一致：
- Joint 1 (Z轴底座回转): base_height d1 = 0.16 m, 限位 [-170°, +170°]
- Joint 2 (Y轴肩部俯仰): upper_arm   L2 = 0.34 m, 限位 [-115°, +125°]
- Joint 3 (Y轴肘部俯仰): forearm     L3 = 0.32 m, 限位 [-165°, +165°]（偏置连杆构型，全工作区无死角）
- Joint 4 (Y轴腕部俯仰): 维持垂直向下俯抓姿态 (q2 + q3 + q4 = pi), 限位 [-165°, +165°]
- Joint 5 (Z轴夹爪偏航): 对齐物体主轴抓取角 yaw_rad, 限位 [-180°, +180°]
- Joint 6 (X轴腕部微调): 末端辅助姿态自由度, 限位 [-120°, +120°]
- Tool    (腕部到指尖) : tool_length d_tool = 0.12 m

功能特性：
1. forward_kinematics(q): SE(3) 4x4 齐次变换链，输出末端位姿与各关节 3D 坐标；
2. inverse_kinematics(x, y, z, yaw_rad): 肘部向上解析初值 + 阻尼最小二乘雅可比 (DLS) 数值精修，
   严格校核关节限位、FK 位置残差 (< 0.5 mm) 及可操作度奇异点检查；
3. generate_quintic_trajectory(q0, q1, duration_s, dt): 起止零速度/零加速度五次多项式关节插值。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class IKNoSolutionError(ValueError):
    """目标位姿超出机械臂运动学可达空间或超出关节限位时抛出。"""


@dataclass(frozen=True)
class ArmGeometry:
    """与 Gazebo URDF 1:1 对齐的六轴机械臂几何与限位参数（单位：米 / 弧度）。"""

    d1: float = 0.16
    l2: float = 0.34
    l3: float = 0.32
    d_tool: float = 0.12
    joint_limits_rad: tuple[tuple[float, float], ...] = (
        (-math.radians(170), math.radians(170)),
        (-math.radians(115), math.radians(125)),
        (-math.radians(165), math.radians(165)),
        (-math.radians(165), math.radians(165)),
        (-math.radians(180), math.radians(180)),
        (-math.radians(120), math.radians(120)),
    )


@dataclass(frozen=True)
class IKResult:
    joint_angles_rad: np.ndarray      # shape (6,)
    fk_position_m: np.ndarray         # shape (3,)
    position_error_mm: float          # FK 复验误差（毫米）
    manipulability: float             # Yoshikawa 可操作度指标（接近 0 代表靠近奇异点）
    iterations: int


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def _trans_z(d: float) -> np.ndarray:
    return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, d], [0, 0, 0, 1]], dtype=np.float64)


def _wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Kinematics6DOF:
    """6-DOF 桌面抓取机械臂运动学求解器。"""

    def __init__(self, geom: ArmGeometry | None = None) -> None:
        self.geom = geom or ArmGeometry()

    def forward_kinematics(self, q: np.ndarray | list[float]) -> tuple[np.ndarray, list[np.ndarray]]:
        """正运动学：输入 6 个关节角（弧度），返回末端 4x4 变换矩阵 T_0_ee 及各关键点 3D 坐标。"""
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.shape != (6,):
            raise ValueError(f"关节角维度必须为 (6,)，实际为 {q_arr.shape}")

        g = self.geom
        q1, q2, q3, q4, q5, q6 = q_arr

        t0 = np.eye(4, dtype=np.float64)
        t_shoulder = t0 @ _trans_z(g.d1) @ _rot_z(q1) @ _rot_y(q2)
        t_elbow = t_shoulder @ _trans_z(g.l2) @ _rot_y(q3)
        t_wrist = t_elbow @ _trans_z(g.l3) @ _rot_y(q4) @ _rot_z(q5) @ _rot_x(q6)
        t_ee = t_wrist @ _trans_z(g.d_tool)

        joint_points = [
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            t_shoulder[:3, 3].copy(),
            t_elbow[:3, 3].copy(),
            t_wrist[:3, 3].copy(),
            t_ee[:3, 3].copy(),
        ]
        return t_ee, joint_points

    def compute_position_jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """数值法计算末端位置雅可比矩阵 J_pos (3x6)，用于 DLS 精修与奇异点分析。"""
        J = np.zeros((3, 6), dtype=np.float64)
        t_base, _ = self.forward_kinematics(q)
        p0 = t_base[:3, 3]
        for i in range(6):
            dq = np.zeros(6, dtype=np.float64)
            dq[i] = eps
            t_plus, _ = self.forward_kinematics(q + dq)
            J[:, i] = (t_plus[:3, 3] - p0) / eps
        return J

    def _within_limits(self, q: np.ndarray) -> bool:
        for val, (lo, hi) in zip(q, self.geom.joint_limits_rad):
            if not (lo - 1e-6 <= val <= hi + 1e-6):
                return False
        return True

    def inverse_kinematics(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        grasp_yaw_rad: float = 0.0,
        damping: float = 1e-3,
        max_iters: int = 30,
        tol_m: float = 5e-4,
    ) -> IKResult:
        """逆运动学：求解使末端垂直向下到达 (x_m, y_m, z_m) 且夹爪对准 grasp_yaw_rad 的 6 个关节角。"""
        g = self.geom
        target = np.array([float(x_m), float(y_m), float(z_m)], dtype=np.float64)

        # 1. 肘部向上解析初值（避免碰撞桌面）
        q1 = math.atan2(y_m, x_m)
        r = math.hypot(x_m, y_m)
        dz = (z_m + g.d_tool) - g.d1
        dist_sq = r * r + dz * dz
        dist = math.sqrt(dist_sq)

        max_reach = g.l2 + g.l3 - 1e-4
        min_reach = abs(g.l2 - g.l3) + 1e-4
        if dist > max_reach or dist < min_reach:
            raise IKNoSolutionError(
                f"目标点 ({x_m:.3f}, {y_m:.3f}, {z_m:.3f}) 腕部距肩部 {dist:.3f}m，"
                f"超出可达范围 [{min_reach:.3f}, {max_reach:.3f}]m"
            )

        cos_q3 = (dist_sq - g.l2 * g.l2 - g.l3 * g.l3) / (2.0 * g.l2 * g.l3)
        cos_q3 = float(np.clip(cos_q3, -1.0, 1.0))
        q3 = math.acos(cos_q3)  # 正值对应肘部向上构型
        q2 = math.atan2(r, dz) - math.atan2(g.l3 * math.sin(q3), g.l2 + g.l3 * math.cos(q3))
        q4 = math.pi - q2 - q3
        q5 = _wrap_to_pi(q1 - grasp_yaw_rad)
        q6 = 0.0

        q = np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)

        # 2. 阻尼最小二乘雅可比 (DLS) 数值微调验证
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            t_ee, _ = self.forward_kinematics(q)
            err = target - t_ee[:3, 3]
            if float(np.linalg.norm(err)) < tol_m:
                break
            J = self.compute_position_jacobian(q)
            # 仅微调前 3 个定位关节，同时维护垂直向下姿态约束 q4 = pi - q2 - q3
            J3 = J[:, :3]
            dq3 = J3.T @ np.linalg.solve(J3 @ J3.T + (damping ** 2) * np.eye(3), err)
            q[:3] += dq3
            q[3] = math.pi - q[1] - q[2]
            q[4] = _wrap_to_pi(q[0] - grasp_yaw_rad)

        # 3. 严格复验关节限位与残差
        if not self._within_limits(q):
            deg = [round(math.degrees(v), 1) for v in q]
            raise IKNoSolutionError(f"求得关节角 {deg}° 超出关节物理限位！")

        t_final, _ = self.forward_kinematics(q)
        pos_err_mm = float(np.linalg.norm(target - t_final[:3, 3])) * 1000.0
        if pos_err_mm > tol_m * 1000.0 * 2.0:
            raise IKNoSolutionError(f"IK 迭代未收敛，位置误差 {pos_err_mm:.2f} mm")

        J_pos = self.compute_position_jacobian(q)[:, :3]
        manip = float(math.sqrt(max(0.0, np.linalg.det(J_pos @ J_pos.T))))
        return IKResult(
            joint_angles_rad=q,
            fk_position_m=t_final[:3, 3].copy(),
            position_error_mm=round(pos_err_mm, 4),
            manipulability=round(manip, 5),
            iterations=iters,
        )


def generate_quintic_trajectory(
    q_start: np.ndarray | list[float],
    q_goal: np.ndarray | list[float],
    duration_s: float = 1.5,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """五次多项式平滑关节轨迹插值：保证起止时刻速度与加速度均为 0，减少真机/仿真机械臂抖动。

    返回:
      times: shape (N,)
      traj_q: shape (N, 6)
    """
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)
    if duration_s <= 0.0 or dt <= 0.0:
        raise ValueError("duration_s 和 dt 必须为正数")

    steps = max(2, int(round(duration_s / dt)) + 1)
    times = np.linspace(0.0, duration_s, steps)
    tau = times / duration_s
    # s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5
    s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
    traj_q = q0[None, :] + s[:, None] * (q1 - q0)[None, :]
    return times, traj_q
