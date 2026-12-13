"""V2.0 自动化测试：验证 6-DOF 机械臂正逆运动学精度 (< 0.5 mm)、可达边界拦截与五次多项式平滑轨迹。"""

import math
import numpy as np

from src.kinematics_6dof import IKNoSolutionError, Kinematics6DOF, generate_quintic_trajectory


def test_fk_ik_roundtrip_across_workspace() -> None:
    kin = Kinematics6DOF()
    test_targets = [
        (0.22, 0.00, 0.04, 0.0),
        (0.35, 0.18, 0.05, math.radians(45)),
        (0.38, -0.20, 0.12, math.radians(-60)),
        (0.12, 0.05, 0.02, math.radians(90)),
        (0.45, 0.25, 0.35, math.radians(-30)),
    ]
    max_err = 0.0
    for x, y, z, yaw in test_targets:
        res = kin.inverse_kinematics(x, y, z, grasp_yaw_rad=yaw)
        assert res.position_error_mm < 0.5, f"IK 误差过大：{res.position_error_mm} mm"
        max_err = max(max_err, res.position_error_mm)
        # 复核末端工具 Z 轴是否严格垂直向下 (0, 0, -1)
        t_ee, _ = kin.forward_kinematics(res.joint_angles_rad)
        tool_z = t_ee[:3, 2]
        assert np.allclose(tool_z, [0.0, 0.0, -1.0], atol=1e-3), f"末端未垂直向下：{tool_z}"
    print(f"[PASS] 6-DOF FK/IK 全工作空间 5 点往返验证通过！最大位置误差 = {max_err:.4f} mm (< 0.5 mm)")


def test_unreachable_target_raises_ik_error() -> None:
    kin = Kinematics6DOF()
    raised = False
    try:
        kin.inverse_kinematics(0.95, 0.0, 0.10)
    except IKNoSolutionError:
        raised = True
    assert raised, "超出臂展的目标点应抛出 IKNoSolutionError！"
    print("[PASS] 超出运动学可达范围的目标点被正确拦截！")


def test_quintic_trajectory_zero_boundary_velocity() -> None:
    q0 = np.zeros(6)
    q1 = np.array([0.5, 0.4, 0.6, 0.3, -0.5, 0.0])
    times, traj = generate_quintic_trajectory(q0, q1, duration_s=1.0, dt=0.01)
    assert np.allclose(traj[0], q0) and np.allclose(traj[-1], q1)
    v_start = np.linalg.norm((traj[1] - traj[0]) / (times[1] - times[0]))
    v_end = np.linalg.norm((traj[-1] - traj[-2]) / (times[-1] - times[-2]))
    assert v_start < 0.02 and v_end < 0.02, f"起止速度应接近 0，实际 start={v_start:.4f}, end={v_end:.4f}"
    print(f"[PASS] 五次多项式平滑轨迹验证通过（起止速度 start={v_start:.4f}, end={v_end:.4f} rad/s ≈ 0）！")


if __name__ == "__main__":
    test_fk_ik_roundtrip_across_workspace()
    test_unreachable_target_raises_ik_error()
    test_quintic_trajectory_zero_boundary_velocity()
    print("\n🎉 V2.0 6-DOF 运动学与轨迹规划测试全部通过！")
