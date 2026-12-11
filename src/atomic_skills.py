"""Stage 5 积木 1：大模型（LLM）风格原子技能库 + 置信度三段路由（对应 REQ-05）。

严格落实模块 5.6 学的【原子技能五条黄金法则】：
1. 原子化：每个技能只做好 1 件小事（看桌面 / 算坐标 / 抓起来 / 放进分拣区）；
2. 清晰命名：严格采用【动词 + 宾语 + 场景】（如 detect_target_on_table），绝不叫 skill_001！
3. 充分描述：SKILL_REGISTRY 写清前置条件、适用场景与限制，方便以后直接喂给 LLM 大模型做 Function Calling！
4. 置信度三段路由：高置信自动放行、中置信人工复核、低置信重拍重试，绝不拿机器人的夹爪去赌运气！
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.arm_interface import SafeArmWrapper
from src.hand_eye_calibration import PlanarHandEyeCalibrator
from src.onnx_detector import Detection, OnnxWorkpieceDetector


# 给 LLM 大模型看的规范“原子技能说明书”（Tool Schema）
SKILL_REGISTRY: list[dict[str, Any]] = [
    {
        "skill_name": "detect_target_on_table",
        "display_name": "桌面目标视觉检测",
        "description": "使用 ONNX 模型检测桌面图像中的指定工件，返回最高置信度目标与像素中心 (u, v)。",
        "preconditions": ["camera_online", "frame_not_black"],
        "max_retries": 3,
    },
    {
        "skill_name": "compute_grasp_pose_from_pixel",
        "display_name": "手眼标定坐标换算",
        "description": "将目标像素中心 (u, v) 通过单应矩阵换算为机械臂底座物理坐标 (x, y, z)（单位：米）。",
        "preconditions": ["target_detected", "calibration_loaded"],
        "max_retries": 1,
    },
    {
        "skill_name": "pick_object_from_table",
        "display_name": "桌面安全抓取工件",
        "description": "控制机械臂经由预抓取悬停点下降、闭合夹爪并安全抬起，全程受工作空间软限位保护。",
        "preconditions": ["pose_within_workspace", "gripper_open"],
        "max_retries": 3,
    },
    {
        "skill_name": "place_object_to_sort_zone",
        "display_name": "放置工件至分拣区",
        "description": "将抓起的工件搬运至左侧分拣区轻放、张开夹爪并回到安全待命位 home。",
        "preconditions": ["object_grasped"],
        "max_retries": 2,
    },
]


def route_by_confidence(conf: float, low_thresh: float, high_thresh: float) -> str:
    """置信度三段路由决策函数（直接对应 sim_v1.yaml 里的 decision 参数！）。

    返回值只能是以下 3 个标准路由指令之一：
    - "AUTO_GRASP"     : conf >= high_thresh（高置信 -> 直接自动放行抓取！）
    - "HUMAN_REVIEW"   : low_thresh <= conf < high_thresh（中置信 -> 不瞎抓，进人工复核队列！）
    - "RETRY_OBSERVE"  : conf < low_thresh（低置信 -> 模糊/逆光，触发重拍重试！）
    """
    # ==========================================================================
    # 【王同学动手区】：把下面这行 raise NotImplementedError 删掉，
    # 亲手补上这 5 行“置信度三段路由”判断代码！（注意保持 4 个空格缩进！）
    #
    # 写法参考：
    # if conf >= high_thresh:
    #     return "AUTO_GRASP"
    # if conf >= low_thresh:
    #     return "HUMAN_REVIEW"
    # return "RETRY_OBSERVE"
    # ==========================================================================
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
    override_conf: float | None = None,
) -> SkillResult:
    """原子技能 1：检测画面，先检查是否黑屏断流，再筛选目标工件。"""
    # 现场防呆：先查画面是不是纯黑（摄像头断流/镜头被完全遮挡）
    if frame_bgr is None or float(frame_bgr.mean()) < 5.0:
        return SkillResult("detect_target_on_table", False, "相机画面异常黑屏/断流（亮度 < 5）", {})

    res = detector.detect(frame_bgr)
    matched: list[Detection] = [d for d in res.detections if d.class_name == target_class]
    if not matched:
        return SkillResult("detect_target_on_table", False, f"桌面未发现目标工件 {target_class}", {})

    best = max(matched, key=lambda d: d.conf)
    conf = float(override_conf) if override_conf is not None else best.conf
    return SkillResult(
        skill_name="detect_target_on_table",
        success=True,
        message=f"发现 {best.class_name}，置信度={conf:.2f}，像素中心=({best.center_uv[0]:.1f}, {best.center_uv[1]:.1f})",
        data={"detection": best, "conf": conf, "center_uv": best.center_uv},
    )


def compute_grasp_pose_from_pixel(
    calibrator: PlanarHandEyeCalibrator,
    center_uv: tuple[float, float],
) -> SkillResult:
    """原子技能 2：手眼标定像素 -> 机械臂底座坐标 (x, y, z)。"""
    x_m, y_m, z_m = calibrator.pixel_to_robot(center_uv[0], center_uv[1])
    return SkillResult(
        skill_name="compute_grasp_pose_from_pixel",
        success=True,
        message=f"标定换算完成 -> 底座坐标 (x={x_m:.3f}m, y={y_m:+.3f}m, z={z_m:.3f}m)",
        data={"pose_m": (x_m, y_m, z_m)},
    )


def pick_object_from_table(
    safe_arm: SafeArmWrapper,
    pose_m: tuple[float, float, float],
    inject_slip_fail: bool = False,
) -> SkillResult:
    """原子技能 3：安全抓取（含预抓取悬停 -> 下降 -> 夹紧 -> 抬起；可注入抓空滑落故障）。"""
    x_m, y_m, z_m = pose_m
    safe_arm.move_to(x_m, y_m, z_m + 0.10)  # 预抓取悬停
    safe_arm.move_to(x_m, y_m, z_m)         # 下降贴近工件
    grasped = safe_arm.grasp()
    safe_arm.move_to(x_m, y_m, z_m + 0.12)  # 抬起检查

    # 模拟现场常见故障：夹爪合上了但传感器/视觉检测发现工件滑落没抓牢！
    if inject_slip_fail or not grasped:
        safe_arm.release()
        return SkillResult("pick_object_from_table", False, "夹爪力控/视觉反馈：工件滑落抓空！", {})
    return SkillResult("pick_object_from_table", True, "工件抓取稳固并已抬离桌面！", {"pose_m": pose_m})


def place_object_to_sort_zone(
    safe_arm: SafeArmWrapper,
    sort_zone_m: tuple[float, float, float] = (0.22, -0.18, 0.05),
) -> SkillResult:
    """原子技能 4：搬运至左侧分拣区轻放并回到安全待命位。"""
    sx, sy, sz = sort_zone_m
    safe_arm.move_to(sx, sy, sz + 0.08)
    safe_arm.move_to(sx, sy, sz)
    safe_arm.release()
    safe_arm.home()
    return SkillResult("place_object_to_sort_zone", True, "已安全放入分拣区并归位 home！", {})
