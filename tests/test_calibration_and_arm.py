"""Stage 4 自动化验收测试（对应需求 REQ-04）：
1. 验证 9 点手眼标定重投影平均误差 < 5.0 mm；
2. 验证合法坐标能正常驱动 SimArm 移动与抓取；
3. 验证危险坐标（低于桌面 z_min 撞桌、或超出臂展 x_max）100% 被 SafeArmWrapper 拦截！
"""

from pathlib import Path

from src.arm_interface import SafeArmWrapper, SimArm, WorkspaceLimitError
from src.config_loader import load_and_validate_config
from src.hand_eye_calibration import build_default_sim_calibration

ROOT = Path(__file__).resolve().parent.parent


def test_calibration_accuracy_under_5mm() -> None:
    _, stats = build_default_sim_calibration()
    assert stats["mean_error_mm"] < 5.0, f"标定平均误差超标：{stats['mean_error_mm']} mm >= 5.0 mm"
    print(f"[PASS] 手眼标定精度达标：平均误差 {stats['mean_error_mm']} mm（最大 {stats['max_error_mm']} mm）< 5.0 mm！")


def test_safe_arm_allows_valid_and_blocks_dangerous_coords() -> None:
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    arm = SafeArmWrapper(SimArm(), cfg["arm"]["workspace_bounds_m"])

    # 1. 安全坐标放行
    arm.move_to(0.25, 0.05, 0.05)
    assert arm.grasp() is True
    print("[PASS] 合法工作区坐标 (0.25, 0.05, 0.05) 顺利放行并完成抓取！")

    # 2. 危险低高度（z=0.005m < z_min=0.02m，会砸桌子！）必须被拦住
    blocked_z = False
    try:
        arm.move_to(0.25, 0.05, 0.005)
    except WorkspaceLimitError as e:
        blocked_z = True
        print(f"[PASS] 危险撞桌高度被成功急停拦截：{e}")
    assert blocked_z, "危险高度 z=0.005m 未被拦截！"

    # 3. 超出机械臂臂展（x=0.90m > x_max=0.45m）必须被拦住
    blocked_x = False
    try:
        arm.move_to(0.90, 0.00, 0.10)
    except WorkspaceLimitError as e:
        blocked_x = True
        print(f"[PASS] 超臂展危险坐标被成功急停拦截：{e}")
    assert blocked_x, "超臂展坐标 x=0.90m 未被拦截！"


if __name__ == "__main__":
    test_calibration_accuracy_under_5mm()
    test_safe_arm_allows_valid_and_blocks_dangerous_coords()
    print("\n🎉 Stage 4 全部自动化安全与标定测试通过！")
