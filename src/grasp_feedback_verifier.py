"""真机同构抓取闭环校验模块（零仿真 /model/*/pose 真值依赖）。

设计目标：
1. 抓起与途中防滑落校验（verify_gripper_holding）：
   - 对齐真实电动平行夹爪（如 Robotiq / 大寰 PGE）的「力限幅闭合 + 位置编码器堵转检测」原理；
   - 统一向双指下发合拢到底指令 GRIPPER_CLOSE_CMD_M (0.002 m, 内距 8 mm)：
     * 若双指未合拢到底且已脱离全开位（0.0085 m <= mean_q <= 0.0340 m，内距 21~72 mm），判定稳固夹住工件；
     * 若双指合拢到底（mean_q < 0.0085 m，内距 < 21 mm），判定抓空或搬运途中工件滑落！
2. 放后入框二次视觉校验（verify_visual_in_sort_zone）：
   - 机械臂退回无遮挡 HOME_POSE 后，读取俯拍相机最新 ONNX 检测与手眼标定坐标 pose_m = [x, y, z]；
   - 校验目标类别新坐标是否落入目标分拣框有效边界内，未进框则自动触发行为树补抓调整。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# 与 desktop_arm_6dof.urdf.xacro 1:1 对齐的夹爪几何与控制常量
GRIPPER_OPEN_M: float = 0.038
GRIPPER_CLOSE_CMD_M: float = 0.002
# 单侧指根偏移 0.008m - 指半厚 0.006m = 0.002m -> 双指内侧间距 = left_q + right_q + 0.004m
FINGER_INNER_OFFSET_PER_SIDE_M: float = 0.002

# 全部目标工件短边/直径位于 36~50mm (对应单指 q ≈ 0.016~0.023m)；抓空合拢到底时 q ≈ 0.002m (内距 8mm)
MIN_HOLD_FINGER_Q_M: float = 0.0085   # 对应双指内距 21.0 mm：低于该阈值代表已合拢到底（抓空/滑落）
MAX_HOLD_FINGER_Q_M: float = 0.0340   # 对应双指内距 72.0 mm：高于该阈值代表夹爪仍处于张开位未闭合
MAX_FINGER_ASYMMETRY_M: float = 0.0180

# 分拣框半尺寸（18x14cm 镂空框，附加 10~15mm 俯拍平面单应性高度透视容差）
SORT_VERIFY_HALF_X_M: float = 0.105
SORT_VERIFY_HALF_Y_M: float = 0.090


@dataclass(frozen=True)
class GripperHoldCheck:
    """基于夹爪关节位置反馈 (/joint_states) 的抓持状态判定结果。"""

    holding: bool
    mean_finger_q_m: float
    inner_gap_mm: float
    asymmetry_mm: float
    reason: str


@dataclass(frozen=True)
class VisualSortBoxCheck:
    """基于俯拍相机二次视觉检测与手眼标定的分拣入框校验结果。"""

    in_box: bool
    detected: bool
    observed_xy_m: tuple[float, float] | None
    observed_conf: float
    offset_mm: float | None
    reason: str


def compute_inner_gap_mm(finger_left_q_m: float, finger_right_q_m: float) -> float:
    """根据左右指关节平移量 (m) 计算双指内侧夹持面真实间距 (mm)。"""
    gap_m = float(finger_left_q_m) + float(finger_right_q_m) + 2.0 * FINGER_INNER_OFFSET_PER_SIDE_M
    return round(max(0.0, gap_m) * 1000.0, 2)


def verify_gripper_holding(
    finger_left_q_m: float,
    finger_right_q_m: float,
    min_hold_q_m: float = MIN_HOLD_FINGER_Q_M,
    max_hold_q_m: float = MAX_HOLD_FINGER_Q_M,
    max_asymmetry_m: float = MAX_FINGER_ASYMMETRY_M,
) -> GripperHoldCheck:
    """通过夹爪关节反馈宽度判断是否成功夹住工件（未合拢到底 = 夹住物体）。"""
    ql = float(finger_left_q_m)
    qr = float(finger_right_q_m)
    mean_q = 0.5 * (ql + qr)
    asym_m = abs(ql - qr)
    gap_mm = compute_inner_gap_mm(ql, qr)
    asym_mm = round(asym_m * 1000.0, 2)

    if mean_q < min_hold_q_m:
        return GripperHoldCheck(
            holding=False,
            mean_finger_q_m=round(mean_q, 5),
            inner_gap_mm=gap_mm,
            asymmetry_mm=asym_mm,
            reason=f"夹爪已合拢到底（双指内距={gap_mm:.1f}mm, q={mean_q:.4f}m < {min_hold_q_m:.4f}m），判定抓空或工件滑落",
        )

    if mean_q > max_hold_q_m:
        return GripperHoldCheck(
            holding=False,
            mean_finger_q_m=round(mean_q, 5),
            inner_gap_mm=gap_mm,
            asymmetry_mm=asym_mm,
            reason=f"夹爪未有效闭合（双指内距={gap_mm:.1f}mm, q={mean_q:.4f}m > {max_hold_q_m:.4f}m）",
        )

    if asym_m > max_asymmetry_m:
        return GripperHoldCheck(
            holding=False,
            mean_finger_q_m=round(mean_q, 5),
            inner_gap_mm=gap_mm,
            asymmetry_mm=asym_mm,
            reason=f"双指闭合严重不对称（|qL-qR|={asym_mm:.1f}mm），夹持不稳定",
        )

    return GripperHoldCheck(
        holding=True,
        mean_finger_q_m=round(mean_q, 5),
        inner_gap_mm=gap_mm,
        asymmetry_mm=asym_mm,
        reason=f"夹爪未合拢到底（双指内距={gap_mm:.1f}mm, q={mean_q:.4f}m），确认稳固夹住工件",
    )


def verify_visual_in_sort_zone(
    detections: Sequence[Mapping[str, Any]],
    target_class: str,
    sort_center_xy_m: tuple[float, float],
    min_conf: float = 0.25,
    half_x_m: float = SORT_VERIFY_HALF_X_M,
    half_y_m: float = SORT_VERIFY_HALF_Y_M,
) -> VisualSortBoxCheck:
    """利用俯拍相机检测结果校验目标新坐标是否落入指定分拣框内。"""
    sx, sy = float(sort_center_xy_m[0]), float(sort_center_xy_m[1])
    candidates: list[tuple[float, float, float]] = []

    for det in detections:
        if det.get("class_name") != target_class:
            continue
        conf = float(det.get("conf", 0.0))
        if conf < min_conf:
            continue
        pose = det.get("pose_m")
        if not pose or len(pose) < 2:
            continue
        candidates.append((conf, float(pose[0]), float(pose[1])))

    if not candidates:
        return VisualSortBoxCheck(
            in_box=False,
            detected=False,
            observed_xy_m=None,
            observed_conf=0.0,
            offset_mm=None,
            reason=f"俯拍相机画面中未检出有效 {target_class}（门槛 conf>={min_conf:.2f}）",
        )

    # 优先检查是否有可靠检测框已落入目标分拣框内（兼容桌面上存在多个同类工件的场景）
    in_box_matches: list[tuple[float, float, float, float]] = []
    nearest_out: tuple[float, float, float, float] | None = None

    for conf, fx, fy in candidates:
        err_mm = round(math.hypot(fx - sx, fy - sy) * 1000.0, 1)
        if abs(fx - sx) <= half_x_m and abs(fy - sy) <= half_y_m:
            in_box_matches.append((conf, fx, fy, err_mm))
        elif nearest_out is None or err_mm < nearest_out[3]:
            nearest_out = (conf, fx, fy, err_mm)

    if in_box_matches:
        # 选框内置信度最高的目标
        best_conf, bx, by, b_err = max(in_box_matches, key=lambda item: item[0])
        return VisualSortBoxCheck(
            in_box=True,
            detected=True,
            observed_xy_m=(round(bx, 4), round(by, 4)),
            observed_conf=round(best_conf, 3),
            offset_mm=b_err,
            reason=(
                f"俯拍视觉入框校验通过：{target_class} 视觉新坐标 ({bx:.3f}, {by:+.3f})m "
                f"位于分拣框内（距中心 {b_err:.1f}mm, conf={best_conf:.2f}）"
            ),
        )

    assert nearest_out is not None
    oconf, ox, oy, oerr = nearest_out
    return VisualSortBoxCheck(
        in_box=False,
        detected=True,
        observed_xy_m=(round(ox, 4), round(oy, 4)),
        observed_conf=round(oconf, 3),
        offset_mm=oerr,
        reason=(
            f"俯拍视觉入框校验未通过：{target_class} 视觉新坐标 ({ox:.3f}, {oy:+.3f})m "
            f"偏离分拣框中心 ({sx:.2f}, {sy:+.2f})m 达 {oerr:.1f}mm"
        ),
    )
