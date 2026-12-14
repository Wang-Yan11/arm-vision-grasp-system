"""V2.0 标准化原子技能库与置信度三段路由模块。

规范：
- 所有技能均遵循【动词 + 宾语 + 场景】命名规范，并在 SKILL_REGISTRY 中声明接口与约束，
  供 src.task_planner（LLM / 中文指令编排器）与 src.grasp_behavior_tree（真行为树）实时调度。
- 彻底移除教学注释与人为硬改置信度逻辑，全部使用真实视觉推理结果与抓取偏航角 yaw_rad。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.arm_interface import SafeArmWrapper
from src.grasp_pose_estimator import estimate_grasp_orientation
from src.hand_eye_calibration import PlanarHandEyeCalibrator
from src.onnx_detector import Detection, OnnxWorkpieceDetector

SKILL_REGISTRY: list[dict[str, Any]] = [
    {
        "skill_name": "detect_target_on_table",
        "display_name": "桌面目标视觉检测与朝向估计",
        "description": "使用 ONNX 模型检测桌面指定工件，并基于最小外接矩形计算抓取偏航角 yaw_rad。",
        "preconditions": ["camera_online", "frame_not_black"],
        "max_retries": 3,
    },
    {
        "skill_name": "compute_grasp_pose_from_pixel",
        "display_name": "手眼标定坐标换算",
        "description": "将目标中心像素 (u, v) 通过单应矩阵换算为机械臂底座物理坐标 (x, y, z)（单位：米）。",
        "preconditions": ["target_detected", "calibration_loaded"],
        "max_retries": 1,
    },
    {
        "skill_name": "pick_object_from_table",
        "display_name": "6-DOF 旋转对齐安全抓取",
        "description": "结合 6-DOF 逆运动学与工作空间软限位，旋转第 6 轴对准 yaw_rad 执行抓取。",
        "preconditions": ["pose_within_workspace", "gripper_open"],
        "max_retries": 3,
    },
    {
        "skill_name": "place_object_to_sort_zone",
        "display_name": "放置工件至指定分拣区",
        "description": "搬运工件至指定分拣区（left / right / center）轻放、张开夹爪并安全归位。",
        "preconditions": ["object_grasped"],
        "max_retries": 2,
    },
    {
        "skill_name": "clear_occluding_object_to_staging",
        "display_name": "移除压盖或遮挡几何体至暂存区",
        "description": "利用 RGB-D 顶层深度切片定位压在目标上方或阻挡下爪的未知几何体，按高层自适应高度抓移至远端清障暂存区。",
        "preconditions": ["rgbd_occluder_detected", "gripper_open"],
        "max_retries": 3,
    },
]


def route_by_confidence(conf: float, low_thresh: float, high_thresh: float) -> str:
    """置信度三段路由：AUTO_GRASP（自动抓）/ HUMAN_REVIEW（人工复核）/ RETRY_OBSERVE（重拍重试）。"""
    if conf >= high_thresh:
        return "AUTO_GRASP"
    if conf >= low_thresh:
        return "HUMAN_REVIEW"
    return "RETRY_OBSERVE"


@dataclass
class SkillResult:
    skill_name: str
    success: bool
    message: str
    data: dict[str, Any]


def detect_target_on_table(
    detector: OnnxWorkpieceDetector,
    frame_bgr: np.ndarray,
    target_class: str,
) -> SkillResult:
    """原子技能 1：检测黑屏异常 + ONNX 目标识别 + 实时抓取偏航角 yaw 估计。"""
    if frame_bgr is None or float(frame_bgr.mean()) < 5.0:
        return SkillResult("detect_target_on_table", False, "相机画面异常黑屏/断流（亮度 < 5）", {})

    res = detector.detect(frame_bgr)
    matched: list[Detection] = [d for d in res.detections if d.class_name == target_class]
    if not matched:
        return SkillResult("detect_target_on_table", False, f"桌面未发现目标工件 {target_class}", {})

    best = max(matched, key=lambda d: d.conf)
    orient = estimate_grasp_orientation(frame_bgr, best.box_xyxy)
    return SkillResult(
        skill_name="detect_target_on_table",
        success=True,
        message=(
            f"发现 {best.class_name}，conf={best.conf:.2f}，像素=({best.center_uv[0]:.1f},{best.center_uv[1]:.1f})，"
            f"抓取角 yaw={np.degrees(orient.yaw_rad):.1f}° (长宽比 {orient.aspect_ratio})"
        ),
        data={
            "detection": best,
            "conf": float(best.conf),
            "center_uv": best.center_uv,
            "yaw_rad": orient.yaw_rad,
            "orientation": orient,
            "inference_ms": res.inference_ms,
        },
    )


def compute_grasp_pose_from_pixel(
    calibrator: PlanarHandEyeCalibrator,
    center_uv: tuple[float, float],
    yaw_rad: float = 0.0,
) -> SkillResult:
    """原子技能 2：手眼标定像素 -> 机械臂底座位姿 (x, y, z, yaw_rad)。"""
    x_m, y_m, z_m = calibrator.pixel_to_robot(center_uv[0], center_uv[1])
    return SkillResult(
        skill_name="compute_grasp_pose_from_pixel",
        success=True,
        message=f"标定换算完成 -> (x={x_m:.3f}m, y={y_m:+.3f}m, z={z_m:.3f}m, yaw={np.degrees(yaw_rad):.1f}°)",
        data={"pose_m": (x_m, y_m, z_m), "yaw_rad": yaw_rad},
    )


def pick_object_from_table(
    safe_arm: SafeArmWrapper,
    pose_m: tuple[float, float, float],
    yaw_rad: float = 0.0,
) -> SkillResult:
    """原子技能 3：6-DOF IK 对齐抓取角安全抓取。"""
    x_m, y_m, z_m = pose_m
    safe_arm.move_to(x_m, y_m, z_m + 0.10, yaw_rad=yaw_rad)
    safe_arm.move_to(x_m, y_m, z_m, yaw_rad=yaw_rad)
    grasped = safe_arm.grasp()
    safe_arm.move_to(x_m, y_m, z_m + 0.12, yaw_rad=yaw_rad)

    if not grasped:
        safe_arm.release()
        return SkillResult("pick_object_from_table", False, "夹爪闭合反馈未夹稳工件", {})
    return SkillResult("pick_object_from_table", True, "工件已按目标偏航角稳固抓起", {"pose_m": pose_m, "yaw_rad": yaw_rad})


def place_object_to_sort_zone(
    safe_arm: SafeArmWrapper,
    sort_zone_m: tuple[float, float, float] = (0.22, -0.18, 0.05),
) -> SkillResult:
    """原子技能 4：搬运至指定分拣区轻放并归位。"""
    sx, sy, sz = sort_zone_m
    safe_arm.move_to(sx, sy, sz + 0.08, yaw_rad=0.0)
    safe_arm.move_to(sx, sy, sz, yaw_rad=0.0)
    safe_arm.release()
    safe_arm.home()
    return SkillResult("place_object_to_sort_zone", True, f"已安全放入分拣区 {sort_zone_m} 并归位", {})
