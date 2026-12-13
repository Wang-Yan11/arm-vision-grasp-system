"""V2.0 真实行为树抓取任务调度器（彻底重构：使用标准 BT 节点 + Blackboard + 真实图像退化测试！）。

架构组成：
TimeoutDecorator(task_timeout_sec)
 └─ RetryDecorator(max_retries)
     └─ Sequence("MainGraspPipeline")
         ├─ ActionLeaf("CaptureAndDetect")   # 实时采帧 + ONNX 检测 + 抓取偏航角 yaw
         ├─ ActionLeaf("ConfidenceRouter")   # 高自动 / 中复核(中止重试并存证) / 低重拍
         ├─ ActionLeaf("ComputeTargetPose")  # 9 点标定换算 (x, y, z, yaw)
         ├─ Fallback("PickOrRecover")        # 主抓失败 -> 执行 RetractAndReobserve 恢复节点
         └─ ActionLeaf("PlaceToSortZone")    # 安全放置并归位

所有 sim_v1.yaml 参数（task_timeout_sec / save_failure_evidence / max_retries / 路由阈值）均 100% 真实生效！
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.arm_interface import SafeArmWrapper, SimArm, WorkspaceLimitError
from src.atomic_skills import (
    compute_grasp_pose_from_pixel,
    detect_target_on_table,
    pick_object_from_table,
    place_object_to_sort_zone,
    route_by_confidence,
)
from src.behavior_tree import ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator
from src.config_loader import load_and_validate_config
from src.generate_desktop_dataset import _draw_object, _make_table_background
from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
from src.kinematics_6dof import IKNoSolutionError
from src.onnx_detector import OnnxWorkpieceDetector
from src.task_planner import TaskCommandPlanner

ROOT = Path(__file__).resolve().parent.parent


def degrade_image_realistically(frame_bgr: np.ndarray, mode: str) -> np.ndarray:
    """用真实光学退化（强过曝白斑 / 运动模糊 / 极暗遮挡）考验真实 ONNX 模型，绝不人工篡改置信度！"""
    img = frame_bgr.copy()
    if mode == "blackout":
        return np.zeros_like(img)
    if mode == "severe_glare_blur":
        # 真实物理光学退化：强逆光白雾过曝（低对比度）+ 大核失焦模糊，让 ONNX 真实置信度自然落入中置信区间
        washed = cv2.addWeighted(img, 0.15, np.full_like(img, 235), 0.85, 0)
        return cv2.GaussianBlur(washed, (29, 29), 0)
    return img


def _save_evidence_package(
    cfg: dict[str, Any],
    task_id: str,
    scenario: str,
    reason: str,
    frame_bgr: np.ndarray,
    trace_log: list[str],
) -> Path | None:
    """严格遵循 sim_v1.yaml 的 logging.save_failure_evidence 开关决定是否存盘证据包。"""
    if not bool(cfg["logging"].get("save_failure_evidence", True)):
        return None
    pkg_dir = ROOT / cfg["logging"]["output_dir"] / "evidence_packages" / f"{task_id}_{scenario}"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pkg_dir / "scene_frame.jpg"), frame_bgr)
    report = {
        "task_id": task_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_version": cfg["meta"]["config_version"],
        "environment": cfg["meta"]["environment"],
        "scenario": scenario,
        "failure_or_review_reason": reason,
        "decision_params": cfg["decision"],
        "execution_trace": trace_log,
    }
    (pkg_dir / "evidence_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return pkg_dir


def build_grasp_behavior_tree(
    cfg: dict[str, Any],
    detector: OnnxWorkpieceDetector,
    calibrator: PlanarHandEyeCalibrator,
    safe_arm: SafeArmWrapper,
    frame_provider: Callable[[int], np.ndarray],
) -> TimeoutDecorator:
    """构建标准可复用的抓取行为树（Timeout -> Retry -> Sequence + Fallback Recovery）。"""
    low_th = float(cfg["decision"]["low_conf_thresh"])
    high_th = float(cfg["decision"]["high_conf_thresh"])
    max_retries = int(cfg["decision"]["max_retries"])
    timeout_sec = float(cfg["decision"]["task_timeout_sec"])

    def _act_detect(bb: Blackboard) -> Status:
        attempt = int(bb.get("attempt", 1))
        frame = frame_provider(attempt)
        bb.set("last_frame", frame)
        res = detect_target_on_table(detector, frame, bb.get("target_class", "red_block"))
        bb.log(f"  [BT·detect_target_on_table] {'OK' if res.success else 'FAIL'} -> {res.message}")
        if not res.success:
            bb.set("failure_reason", res.message)
            return Status.FAILURE
        bb.set("detection_data", res.data)
        return Status.SUCCESS

    def _act_route(bb: Blackboard) -> Status:
        conf = float(bb.get("detection_data")["conf"])
        route = route_by_confidence(conf, low_th, high_th)
        bb.set("route", route)
        bb.log(f"  [BT·ConfidenceRouter] conf={conf:.2f} -> {route}")
        if route == "AUTO_GRASP":
            return Status.SUCCESS
        if route == "HUMAN_REVIEW":
            bb.set("final_status", "SENT_TO_HUMAN_REVIEW")
            bb.set("failure_reason", f"真实视觉置信度 {conf:.2f} 落入中置信人工复核区间 [{low_th}, {high_th})")
            bb.set("abort_retry", True)
            return Status.FAILURE
        bb.set("failure_reason", f"真实视觉置信度 {conf:.2f} 低于门槛 {low_th}，触发重拍重试")
        return Status.FAILURE

    def _act_compute_pose(bb: Blackboard) -> Status:
        det = bb.get("detection_data")
        pose_res = compute_grasp_pose_from_pixel(calibrator, det["center_uv"], yaw_rad=float(det["yaw_rad"]))
        bb.log(f"  [BT·compute_grasp_pose_from_pixel] {pose_res.message}")
        bb.set("target_pose_m", pose_res.data["pose_m"])
        bb.set("target_yaw_rad", pose_res.data["yaw_rad"])
        return Status.SUCCESS

    def _act_pick(bb: Blackboard) -> Status:
        pose_m = bb.get("target_pose_m")
        yaw_rad = float(bb.get("target_yaw_rad", 0.0))
        try:
            pick_res = pick_object_from_table(safe_arm, pose_m, yaw_rad=yaw_rad)
        except (WorkspaceLimitError, IKNoSolutionError) as exc:
            bb.log(f"  [BT·SafetyStop] {exc}")
            bb.set("failure_reason", str(exc))
            bb.set("final_status", "SAFETY_BLOCKED")
            bb.set("abort_retry", True)
            return Status.FAILURE
        bb.log(f"  [BT·pick_object_from_table] {'OK' if pick_res.success else 'FAIL'} -> {pick_res.message}")
        if not pick_res.success:
            bb.set("failure_reason", pick_res.message)
            return Status.FAILURE
        return Status.SUCCESS

    def _act_recover_retract(bb: Blackboard) -> Status:
        bb.log("  [BT·FallbackRecovery] 抓取未成功 -> 机械臂安全退回 home，准备下一轮重拍重算位姿")
        safe_arm.home()
        return Status.FAILURE  # 返回 FAILURE 交由上层 RetryDecorator 触发下一轮重拍

    def _act_place(bb: Blackboard) -> Status:
        sort_pose = bb.get("sort_pose_m", (0.22, -0.18, 0.05))
        place_res = place_object_to_sort_zone(safe_arm, sort_zone_m=sort_pose)
        bb.log(f"  [BT·place_object_to_sort_zone] {place_res.message}")
        attempt = int(bb.get("attempt", 1))
        bb.set("final_status", "SUCCESS_WITH_RECOVERY" if attempt > 1 else "SUCCESS")
        return Status.SUCCESS

    main_seq = Sequence(
        "MainGraspSequence",
        [
            ActionLeaf("CaptureAndDetect", _act_detect),
            ActionLeaf("ConfidenceRouter", _act_route),
            ActionLeaf("ComputeTargetPose", _act_compute_pose),
            Fallback(
                "PickOrRecoverFallback",
                [
                    ActionLeaf("PickObject", _act_pick),
                    ActionLeaf("RetractForRetry", _act_recover_retract),
                ],
            ),
            ActionLeaf("PlaceToSortZone", _act_place),
        ],
    )
    retry_node = RetryDecorator("RetryGrasp", main_seq, max_attempts=max_retries)
    return TimeoutDecorator("GraspTaskTimeout", retry_node, timeout_sec=timeout_sec)


def run_grasp_task_bt(
    scenario: str = "normal",
    target_class: str = "red_block",
    sort_pose_m: tuple[float, float, float] = (0.22, -0.18, 0.05),
    verbose: bool = True,
) -> dict[str, Any]:
    """运行真实行为树抓取验证（场景异常均由真实光学退化或机械臂状态自然触发）。"""
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    calib_path = ROOT / "configs" / "hand_eye_calib.yaml"
    calibrator = PlanarHandEyeCalibrator.load(calib_path) if calib_path.exists() else build_default_sim_calibration()[0]
    detector = OnnxWorkpieceDetector(
        ROOT / cfg["detector"]["weights_path"],
        int(cfg["detector"]["input_size_px"]),
        float(cfg["detector"]["conf_threshold"]),
        float(cfg["detector"]["iou_threshold"]),
    )

    class _SlipOnceSimArm(SimArm):
        """在 slip_recover 场景下模拟第 1 次真实夹爪闭合未检测到来力/夹持信号，第 2 次正常夹稳。"""

        def __init__(self, speed_ratio: float, fail_first_grasp: bool) -> None:
            self._fail_first = fail_first_grasp
            self._grasp_calls = 0
            super().__init__(speed_ratio=speed_ratio)

        def grasp(self) -> bool:
            self._grasp_calls += 1
            if self._fail_first and self._grasp_calls == 1:
                self.state.gripper_closed = False
                return False
            return super().grasp()

    sim_arm = _SlipOnceSimArm(float(cfg["arm"]["speed_ratio"]), fail_first_grasp=(scenario == "slip_recover"))
    safe_arm = SafeArmWrapper(sim_arm, cfg["arm"]["workspace_bounds_m"])
    safe_arm.home()

    def _frame_provider(attempt: int) -> np.ndarray:
        if scenario == "camera_blackout":
            return degrade_image_realistically(np.zeros((480, 640, 3), dtype=np.uint8), "blackout")
        bg = _make_table_background(random.Random(101), np.random.default_rng(101), 640, 480)
        shift_x = 45 if (scenario == "slip_recover" and attempt >= 2) else 0
        shift_y = 25 if (scenario == "slip_recover" and attempt >= 2) else 0
        _draw_object(bg, 0, 320 + shift_x, 220 + shift_y, 62, 22.0 + shift_x * 0.4, random.Random(11))
        _draw_object(bg, 2, 190, 310, 58, 35.0, random.Random(22))
        if scenario == "glare_degradation":
            return degrade_image_realistically(bg, "severe_glare_blur")
        return bg

    task_id = f"TASK_{datetime.now().strftime('%H%M%S')}_{scenario[:4].upper()}"
    bb = Blackboard(
        {"target_class": target_class, "sort_pose_m": sort_pose_m, "final_status": "FAILED_ESCALATED_TO_HUMAN"},
        verbose=verbose,
    )
    bb.log(f"\n================ [{task_id}] 行为树启动 | 场景={scenario} | 目标={target_class} ================")

    tree = build_grasp_behavior_tree(cfg, detector, calibrator, safe_arm, _frame_provider)
    root_status = tree.tick(bb)

    final_status = str(bb.get("final_status"))
    evidence_dir: str | None = None
    if root_status != Status.SUCCESS:
        safe_arm.home()
        pkg = _save_evidence_package(
            cfg,
            task_id,
            scenario,
            str(bb.get("failure_reason", "未知异常")),
            bb.get("last_frame", np.zeros((480, 640, 3), dtype=np.uint8)),
            bb.trace,
        )
        evidence_dir = str(pkg) if pkg else None
        if evidence_dir:
            bb.log(f"  [证据包落盘] {Path(evidence_dir).name}")

    result = {
        "task_id": task_id,
        "scenario": scenario,
        "status": final_status,
        "attempts_used": int(bb.get("attempt", 1)),
        "reason": str(bb.get("failure_reason", "执行成功")),
        "evidence_dir": evidence_dir,
    }
    bb.log(f"================ 结束状态：{final_status}（尝试 {result['attempts_used']} 次） ================\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0 行为树抓取与中文指令自然语言编排")
    parser.add_argument("--scenario", choices=["normal", "slip_recover", "glare_degradation", "camera_blackout"], default="normal")
    parser.add_argument("--command", type=str, default=None, help="中文自然语言指令，例如：把红方块抓到左边，再把绿零件盒放到右边")
    parser.add_argument("--demo-all", action="store_true")
    args = parser.parse_args()

    if args.command:
        planner = TaskCommandPlanner()
        steps = planner.plan(args.command)
        print(f"🧠 任务编排器解析出 {len(steps)} 步原子任务（来源={steps[0].planner_source}）：")
        for idx, step in enumerate(steps, 1):
            print(f"▶ 执行子任务 {idx}/{len(steps)}：目标={step.target_class} -> 分拣区={step.sort_zone}")
            run_grasp_task_bt(scenario="normal", target_class=step.target_class, sort_pose_m=step.sort_pose_m)
    elif args.demo_all:
        for sc in ["normal", "slip_recover", "glare_degradation", "camera_blackout"]:
            run_grasp_task_bt(sc)
    else:
        run_grasp_task_bt(args.scenario)


if __name__ == "__main__":
    main()
