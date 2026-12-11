"""Stage 5 积木 2：行为树主控 + LLM 4 步失败自救重规划 + 混沌故障注入与证据包存证（REQ-05）。

完整覆盖课程最核心的 3 大工程思想：
1. 行为树顺序执行 + 回退自救：把【正常抓放】和【出事重拍重规划】装进同一套清晰状态流；
2. 4 步自救闭环（对应模块 5.6）：
   ① 检测失败/滑落 -> ② 重新拍照观察桌面 -> ③ 决策重规划（重算偏移坐标/换策略）-> ④ 执行修复并验证（超过 max_retries=3 安全停机转人工！）
3. 先保现场证据再排查（对应模块 5.6 铁律 1）：
   只要进入人工复核或连续失败报警，立刻自动打包【故障证据包】（现场截图 + JSON 日志 + 配置版本 + 任务ID）！
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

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
from src.config_loader import load_and_validate_config
from src.generate_desktop_dataset import _draw_object, _make_table_background
from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
from src.onnx_detector import OnnxWorkpieceDetector

ROOT = Path(__file__).resolve().parent.parent


def _render_scene_frame(scenario: str, attempt: int) -> np.ndarray:
    """按混沌故障注入场景渲染当前一帧桌面画面（模拟真实相机实时重拍！）。"""
    if scenario == "camera_blackout":
        # 模拟摄像头断流/被遮挡：全黑画面
        return np.zeros((480, 640, 3), dtype=np.uint8)

    bg = _make_table_background(random.Random(101), np.random.default_rng(101), 640, 480)
    # 如果是 slip_recover（物体被碰歪自救）：第 1 次在 (320, 220)，抓空被碰歪后第 2 次重拍发现移到了 (365, 245)！
    shift_x = 45 if (scenario == "slip_recover" and attempt >= 2) else 0
    shift_y = 25 if (scenario == "slip_recover" and attempt >= 2) else 0
    _draw_object(bg, 0, 320 + shift_x, 220 + shift_y, 62, 15.0 + shift_x * 0.4, random.Random(11))
    _draw_object(bg, 1, 180, 300, 56, 0.0, random.Random(22))
    return bg


def _save_evidence_package(
    cfg: dict[str, Any],
    task_id: str,
    scenario: str,
    reason: str,
    frame_bgr: np.ndarray,
    trace_log: list[str],
) -> Path:
    """落盘【现场故障证据包】：案发现场截图 + 版本/参数/状态日志 JSON（模块 5.6 铁律 1！）。"""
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
    (pkg_dir / "evidence_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return pkg_dir


def run_grasp_task_bt(
    scenario: str = "normal",
    target_class: str = "red_block",
    verbose: bool = True,
) -> dict[str, Any]:
    """执行一次完整的【行为树 + 原子技能 + 4 步失败重规划】抓取任务。"""
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    calib_path = ROOT / "configs" / "hand_eye_calib.yaml"
    calibrator = PlanarHandEyeCalibrator.load(calib_path) if calib_path.exists() else build_default_sim_calibration()[0]

    detector = OnnxWorkpieceDetector(
        onnx_path=ROOT / cfg["detector"]["weights_path"],
        input_size=int(cfg["detector"]["input_size_px"]),
        conf_thresh=float(cfg["detector"]["conf_threshold"]),
        iou_thresh=float(cfg["detector"]["iou_threshold"]),
    )
    safe_arm = SafeArmWrapper(SimArm(float(cfg["arm"]["speed_ratio"])), cfg["arm"]["workspace_bounds_m"])
    safe_arm.home()

    low_th = float(cfg["decision"]["low_conf_thresh"])
    high_th = float(cfg["decision"]["high_conf_thresh"])
    max_retries = int(cfg["decision"]["max_retries"])

    task_id = f"TASK_{datetime.now().strftime('%H%M%S')}_{scenario[:4].upper()}"
    trace: list[str] = []

    def log(msg: str) -> None:
        trace.append(msg)
        if verbose:
            print(msg)

    log(f"\n================ [{task_id}] 启动场景：{scenario} | 目标：{target_class} ================")

    final_status = "FAILED_ESCALATED_TO_HUMAN"
    final_reason = ""
    attempts_used = 0
    evidence_dir: str | None = None
    last_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    for attempt in range(1, max_retries + 1):
        attempts_used = attempt
        log(f"--- [第 {attempt}/{max_retries} 次尝试] 行为树顺序执行开始 ---")

        # 节点 1：实时拍照 + 原子技能 detect_target_on_table
        last_frame = _render_scene_frame(scenario, attempt)
        # 在 low_conf_review 场景故意模拟反光导致置信度掉到 0.58（落入中置信人工复核区间！）
        fake_conf = 0.58 if scenario == "low_conf_review" else None
        det_res = detect_target_on_table(detector, last_frame, target_class, override_conf=fake_conf)
        log(f"  [技能1 · detect_target_on_table] {'成功' if det_res.success else '失败'} -> {det_res.message}")

        if not det_res.success:
            final_reason = det_res.message
            log("  [4步自救触发] ① 检测失败 -> ② 准备重新拍照观察 -> ③ 重规划等待下一帧...")
            continue

        # 节点 2：置信度三段路由（调用王同学亲手写的 route_by_confidence！）
        conf = float(det_res.data["conf"])
        route = route_by_confidence(conf, low_th, high_th)
        log(f"  [三段路由决策] conf={conf:.2f} (低<{low_th} / 高>={high_th}) -> 路由指令：{route}")

        if route == "HUMAN_REVIEW":
            final_status = "SENT_TO_HUMAN_REVIEW"
            final_reason = f"置信度 {conf:.2f} 处于中置信区间 [{low_th}, {high_th})，为安全起见转人工复核"
            pkg = _save_evidence_package(cfg, task_id, scenario, final_reason, last_frame, trace)
            evidence_dir = str(pkg)
            log(f"  [安全降级] 已停止自动抓取，转入人工复核队列！证据包已存盘：{pkg.name}")
            break

        if route == "RETRY_OBSERVE":
            final_reason = f"置信度 {conf:.2f} 过低(<{low_th})，触发重拍重试"
            log("  [4步自救触发] 低置信度 -> 重新调整曝光/重拍观察...")
            continue

        # 节点 3：原子技能 compute_grasp_pose_from_pixel（像素 -> 机械臂坐标）
        pose_res = compute_grasp_pose_from_pixel(calibrator, det_res.data["center_uv"])
        log(f"  [技能2 · compute_grasp_pose_from_pixel] {pose_res.message}")

        # 节点 4：原子技能 pick_object_from_table（在 slip_recover 第 1 次尝试时故意注入抓空滑落！）
        inject_slip = scenario == "slip_recover" and attempt == 1
        try:
            pick_res = pick_object_from_table(safe_arm, pose_res.data["pose_m"], inject_slip_fail=inject_slip)
        except WorkspaceLimitError as exc:
            final_reason = str(exc)
            log(f"  [安全急停拦截] {exc}")
            break

        log(f"  [技能3 · pick_object_from_table] {'成功' if pick_res.success else '失败'} -> {pick_res.message}")
        if not pick_res.success:
            final_reason = pick_res.message
            log("  [4步自救触发] ① 检测到工件滑落 -> ② 机械臂退回重拍桌面 -> ③ 重算碰歪后的新坐标 -> ④ 发起第 2 次精准补抓！")
            safe_arm.home()
            continue

        # 节点 5：原子技能 place_object_to_sort_zone（安全放置并归位）
        place_res = place_object_to_sort_zone(safe_arm)
        log(f"  [技能4 · place_object_to_sort_zone] {place_res.message}")
        final_status = "SUCCESS_WITH_RECOVERY" if attempt > 1 else "SUCCESS"
        final_reason = "正常黄金路径一次完成" if attempt == 1 else f"第 1 次滑落后通过重拍重规划在第 {attempt} 次自救成功！"
        break

    # 若重试耗尽仍失败 -> 安全停机归位 + 自动保存故障证据包（绝不死循环！）
    if final_status == "FAILED_ESCALATED_TO_HUMAN":
        safe_arm.home()
        pkg = _save_evidence_package(cfg, task_id, scenario, f"连续 {max_retries} 次重试失败：{final_reason}", last_frame, trace)
        evidence_dir = str(pkg)
        log(f"  [达到重试上限 {max_retries} 次] 安全停机归位并报警转人工！故障证据包已保存：{pkg.name}")

    result = {
        "task_id": task_id,
        "scenario": scenario,
        "status": final_status,
        "attempts_used": attempts_used,
        "reason": final_reason,
        "evidence_dir": evidence_dir,
    }
    log(f"================ 结束状态：{final_status}（共尝试 {attempts_used} 次） ================\n")
    return result


def run_all_scenarios() -> list[dict[str, Any]]:
    scenarios = ["normal", "slip_recover", "low_conf_review", "camera_blackout"]
    results = [run_grasp_task_bt(s) for s in scenarios]
    out_path = ROOT / "outputs" / "stage5_bt_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("📋 Stage 5 四大场景混沌演练汇总表：")
    for r in results:
        ev = f" | 证据包: {Path(r['evidence_dir']).name}" if r["evidence_dir"] else ""
        print(f"   • {r['scenario']:16s} -> {r['status']:25s} (尝试 {r['attempts_used']} 次){ev}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 行为树抓取调度与混沌故障自救演练")
    parser.add_argument(
        "--scenario",
        choices=["normal", "slip_recover", "low_conf_review", "camera_blackout"],
        default="normal",
        help="选择演练场景",
    )
    parser.add_argument("--demo-all", action="store_true", help="一键跑完全部 4 种正常/异常/故障演练场景")
    args = parser.parse_args()
    if args.demo_all:
        run_all_scenarios()
    else:
        run_grasp_task_bt(args.scenario)


if __name__ == "__main__":
    main()
