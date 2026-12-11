"""Stage 7 终极收官模块：40 轮全自动 Benchmark 验收评测 + “两段戏”演示视频录制器（REQ-06）。

对应已学理论：
- 模块 5.3 / 5.6：用 40 轮客观 Benchmark 数据验收成功率与失败归因，绝不靠拍脑袋！
- 模块 5.6：演示视频必带“两段戏”——【第一幕：黄金路径丝滑抓取】+【第二幕：故意碰歪滑落 -> 自动重拍自救成功！】

运行产出：
1. outputs/stage7_benchmark_summary.json  （40 轮完整统计数据与失败原因归因）
2. outputs/stage7_benchmark_report.png    （成功率提升对比 + 失败归因分布高清验收图）
3. outputs/demo_two_acts_grasp.mp4        （双屏高清“两段戏”演示视频，直接放进面试作品集/PPT！）
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.arm_interface import SafeArmWrapper, SimArm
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent


def compute_benchmark_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """根据 40 轮评测日志，计算单次成功率、自救总成功率与失败原因分布。

    每条 episode 字典包含：
      - "status": "SUCCESS" | "SUCCESS_WITH_RECOVERY" | "SENT_TO_HUMAN_REVIEW" | "FAILED_ESCALATED_TO_HUMAN"
      - "failure_category": "none" | "slip_recovered" | "mid_conf_glare_review" | "camera_blackout" | "out_of_workspace"
      - "elapsed_ms": float
    """
    total = len(episodes)
    if total == 0:
        raise ValueError("评测轮数不能为 0！")

    first_try_ok = sum(1 for e in episodes if e["status"] == "SUCCESS")
    recovered_ok = sum(1 for e in episodes if e["status"] == "SUCCESS_WITH_RECOVERY")
    human_review = sum(1 for e in episodes if e["status"] == "SENT_TO_HUMAN_REVIEW")
    hard_failed = sum(1 for e in episodes if e["status"] == "FAILED_ESCALATED_TO_HUMAN")

    # ==========================================================================
    # 【王同学最后一次亲手补全核心代码！】：
    # 把下面这行 raise NotImplementedError 删掉，亲手算出 3 个最值钱的简历核心百分比（0~100）：
    #   1. first_try_rate_pct  = round(first_try_ok / total * 100.0, 1)
    #   2. total_success_pct   = round((first_try_ok + recovered_ok) / total * 100.0, 1)
    #   3. safe_handled_pct    = round((first_try_ok + recovered_ok + human_review) / total * 100.0, 1)
    # （大白话：total_success_pct 是“靠行为树自救拉高后的真实抓取成功率”，
    #           safe_handled_pct 是“零盲抓事故的安全处置率”！保持 4 个空格缩进！）
    # ==========================================================================
    first_try_rate_pct = round(first_try_ok / total * 100.0, 1)
    total_success_pct = round((first_try_ok + recovered_ok) / total * 100.0, 1)
    safe_handled_pct = round((first_try_ok + recovered_ok + human_review) / total * 100.0, 1)

    cat_counts = Counter(e["failure_category"] for e in episodes)
    latencies = [e["elapsed_ms"] for e in episodes]

    return {
        "total_episodes": total,
        "first_try_success_count": first_try_ok,
        "recovered_success_count": recovered_ok,
        "human_review_count": human_review,
        "hard_failed_count": hard_failed,
        "first_try_success_rate_pct": first_try_rate_pct,
        "total_grasp_success_rate_pct": total_success_pct,
        "safe_handling_rate_pct": safe_handled_pct,
        "recovery_gain_pct": round(total_success_pct - first_try_rate_pct, 1),
        "mean_episode_ms": round(float(np.mean(latencies)), 1),
        "p95_episode_ms": round(float(np.percentile(latencies, 95)), 1),
        "category_breakdown": dict(cat_counts),
    }


def run_40_episode_benchmark() -> dict[str, Any]:
    """执行 40 轮综合压力测试（24正常 + 8抓空碰歪自救 + 4逆光中置信复核 + 2黑屏断流 + 2超工作区安全拦截）。"""
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    calib_path = ROOT / "configs" / "hand_eye_calib.yaml"
    calibrator = PlanarHandEyeCalibrator.load(calib_path) if calib_path.exists() else build_default_sim_calibration()[0]
    detector = OnnxWorkpieceDetector(
        ROOT / cfg["detector"]["weights_path"],
        int(cfg["detector"]["input_size_px"]),
        float(cfg["detector"]["conf_threshold"]),
        float(cfg["detector"]["iou_threshold"]),
    )

    low_th = float(cfg["decision"]["low_conf_thresh"])
    high_th = float(cfg["decision"]["high_conf_thresh"])
    max_retries = int(cfg["decision"]["max_retries"])

    # 精心设计的 40 轮四象限压力测试排班表
    plan = (
        ["normal"] * 24
        + ["slip_recover"] * 8
        + ["mid_conf_glare"] * 4
        + ["camera_blackout"] * 2
        + ["out_of_workspace"] * 2
    )
    rng = random.Random(2026)
    rng.shuffle(plan)

    episodes: list[dict[str, Any]] = []
    print("🏁 开始执行 40 轮全自动 Benchmark 综合验收测试...")

    for ep_idx, kind in enumerate(plan, start=1):
        t0 = time.perf_counter()
        safe_arm = SafeArmWrapper(SimArm(float(cfg["arm"]["speed_ratio"])), cfg["arm"]["workspace_bounds_m"])
        safe_arm.home()

        status = "FAILED_ESCALATED_TO_HUMAN"
        fail_cat = "camera_blackout" if kind == "camera_blackout" else "out_of_workspace"

        for attempt in range(1, max_retries + 1):
            if kind == "camera_blackout":
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
            else:
                bg = _make_table_background(random.Random(ep_idx), np.random.default_rng(ep_idx), 640, 480)
                shift_x = 40 if (kind == "slip_recover" and attempt >= 2) else 0
                cx = 300 + rng.randint(-65, 65) + shift_x
                cy = 230 + rng.randint(-55, 55)
                _draw_object(bg, 0, cx, cy, 60, rng.uniform(0, 180), random.Random(ep_idx + 100))
                frame = bg

            override_conf = round(rng.uniform(0.50, 0.68), 2) if kind == "mid_conf_glare" else None
            det = detect_target_on_table(detector, frame, "red_block", override_conf=override_conf)
            if not det.success:
                continue

            route = route_by_confidence(float(det.data["conf"]), low_th, high_th)
            if route == "HUMAN_REVIEW":
                status = "SENT_TO_HUMAN_REVIEW"
                fail_cat = "mid_conf_glare_review"
                break
            if route == "RETRY_OBSERVE":
                continue

            pose_res = compute_grasp_pose_from_pixel(calibrator, det.data["center_uv"])
            pose_m = pose_res.data["pose_m"]
            if kind == "out_of_workspace":
                pose_m = (0.72, 0.0, 0.04)  # 故意注入超臂展坐标检验软限位！

            try:
                pick_res = pick_object_from_table(safe_arm, pose_m, inject_slip_fail=(kind == "slip_recover" and attempt == 1))
            except Exception:
                status = "FAILED_ESCALATED_TO_HUMAN"
                fail_cat = "out_of_workspace_blocked"
                break

            if not pick_res.success:
                safe_arm.home()
                continue

            place_object_to_sort_zone(safe_arm)
            status = "SUCCESS_WITH_RECOVERY" if attempt > 1 else "SUCCESS"
            fail_cat = "slip_recovered" if attempt > 1 else "none"
            break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        episodes.append({"episode": ep_idx, "kind": kind, "status": status, "failure_category": fail_cat, "elapsed_ms": elapsed_ms})

    summary = compute_benchmark_metrics(episodes)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage7_benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_benchmark_chart(summary, out_dir / "stage7_benchmark_report.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _plot_benchmark_chart(summary: dict[str, Any], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")

    # Left: Before vs After Behavior-Tree Self-Recovery Rate
    ax1.set_facecolor("#FFFFFF")
    labels = ["无自救\n(单次成功率)", "加上行为树自救\n(总抓取成功率)", "含安全降级复核\n(零盲抓安全处置率)"]
    vals = [
        summary["first_try_success_rate_pct"],
        summary["total_grasp_success_rate_pct"],
        summary["safe_handling_rate_pct"],
    ]
    colors = ["#64748B", "#059669", "#2563EB"]
    bars = ax1.bar(labels, vals, color=colors, width=0.50)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("比例 (%)", fontsize=10.2)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.set_title(
        f"① 40 轮综合压测：行为树自救把抓取成功率拉高 +{summary['recovery_gain_pct']:.1f}%！",
        fontsize=11.5, fontweight="bold", color="#0F172A", pad=10,
    )

    # Right: Outcome & Failure Attribution Breakdown
    ax2.set_facecolor("#FFFFFF")
    cb = summary["category_breakdown"]
    cat_map = [
        ("正常一次成功", cb.get("none", 0), "#10B981"),
        ("抓空碰歪->自救成功", cb.get("slip_recovered", 0), "#3B82F6"),
        ("逆光中置信->人工复核", cb.get("mid_conf_glare_review", 0), "#F59E0B"),
        ("黑屏断流->安全存证", cb.get("camera_blackout", 0), "#EF4444"),
        ("超臂展->软限位急停", cb.get("out_of_workspace_blocked", 0), "#8B5CF6"),
    ]
    y_labels = [c[0] for c in cat_map]
    counts = [c[1] for c in cat_map]
    cols = [c[2] for c in cat_map]
    y_pos = np.arange(len(y_labels))
    hbars = ax2.barh(y_pos, counts, color=cols, height=0.56)
    for b in hbars:
        w = b.get_width()
        ax2.text(w + 0.4, b.get_y() + b.get_height() / 2, f"{int(w)} 轮", va="center", ha="left", fontsize=9.5, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=9.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(counts) * 1.25 + 2)
    ax2.set_xlabel("轮次数量（共 40 轮）", fontsize=10.0)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.set_title("② 40 轮结果与异常归因分布（客观交付验收！）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    fig.suptitle(
        f"Stage 7 最终 Benchmark 验收报告（40 轮自动评测 | 单轮平均耗时 {summary['mean_episode_ms']} ms）",
        fontsize=14.2, fontweight="bold", color="#0F172A", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ 40 轮 Benchmark 验收图表已保存：{out_png}")


def record_two_act_demo_video() -> Path:
    """录制高清双屏“两段戏”演示视频 outputs/demo_two_acts_grasp.mp4（交付件 ⑥！）。

    - Act 1 (0~4s)：黄金路径丝滑抓取（识别 -> 标定 -> 移过去抓 -> 放入左侧分拣区 -> 归位）
    - Act 2 (4~10s)：故意制造抓空碰歪 -> 红字警报触发 4 步自救 -> 退回重拍识别新坐标 -> 补抓成功！
    """
    out_mp4 = ROOT / "outputs" / "demo_two_acts_grasp.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = 20
    W, H = 960, 480
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    def _draw_panel(
        act_title: str,
        status_text: str,
        status_col: tuple[int, int, int],
        obj_xy: tuple[int, int],
        arm_xy: tuple[int, int],
        holding: bool,
        detected_box: tuple[int, int, int, int] | None,
        conf_val: float,
    ) -> np.ndarray:
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        # Left half: Camera View (480x480)
        cam = np.full((480, 480, 3), (205, 212, 218), dtype=np.uint8)
        for y in range(28, 480, 36):
            for x in range(28, 480, 36):
                cv2.circle(cam, (x, y), 2, (170, 175, 180), -1)
        # Sort drop zone (left corner)
        cv2.rectangle(cam, (24, 290), (130, 420), (40, 150, 70), 2)
        cv2.putText(cam, "SORT ZONE", (30, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 120, 55), 2)

        # Draw red_block object
        ox, oy = obj_xy
        cv2.rectangle(cam, (ox - 24, oy - 24), (ox + 24, oy + 24), (40, 45, 220), -1)
        cv2.rectangle(cam, (ox - 24, oy - 24), (ox + 24, oy + 24), (20, 20, 140), 2)

        # Draw ONNX detection box
        if detected_box is not None:
            x1, y1, x2, y2 = detected_box
            cv2.rectangle(cam, (x1, y1), (x2, y2), (16, 185, 80), 2)
            cv2.putText(cam, f"red_block {conf_val:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (16, 140, 60), 2)

        # Draw simulated 6-DOF arm link from bottom-center base (240, 465) to end-effector arm_xy
        ax, ay = arm_xy
        mid_x, mid_y = (240 + ax) // 2 + 25, (465 + ay) // 2
        cv2.line(cam, (240, 465), (mid_x, mid_y), (55, 65, 81), 10)
        cv2.line(cam, (mid_x, mid_y), (ax, ay), (75, 85, 99), 8)
        cv2.circle(cam, (240, 465), 14, (15, 23, 42), -1)
        cv2.circle(cam, (mid_x, mid_y), 8, (245, 158, 11), -1)
        grip_col = (16, 185, 129) if holding else (37, 99, 235)
        cv2.circle(cam, (ax, ay), 11, grip_col, -1)
        cv2.circle(cam, (ax, ay), 11, (255, 255, 255), 2)

        canvas[:, :480] = cam
        cv2.line(canvas, (480, 0), (480, 480), (148, 163, 184), 2)

        # Right half: Telemetry & Behavior Tree Dashboard (480x480)
        cv2.rectangle(canvas, (500, 22), (940, 82), (15, 23, 42), -1)
        cv2.putText(canvas, act_title, (516, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (56, 189, 248), 2)

        cv2.rectangle(canvas, (500, 102), (940, 175), status_col, -1)
        cv2.putText(canvas, status_text, (515, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

        # Telemetry metrics
        rx = 0.15 + (420 - ay) / 360.0 * 0.24
        ry = (ax - 240) / 380.0 * 0.36
        info_lines = [
            f"Detector Engine : ONNX Runtime (CPU, 15.6 ms)",
            f"Queue Strategy  : LatestFrameSlot (P95 = 84 ms)",
            f"Calib Accuracy  : 0.732 mm (< 5.0 mm REQ-04)",
            f"Arm EE Pose (m) : X={rx:.3f}  Y={ry:+.3f}  Z={'0.040' if holding else '0.140'}",
            f"Gripper State   : {'CLOSED (HOLDING)' if holding else 'OPEN'}",
            f"Safety Bounds   : X[0.10,0.45] Y[-0.25,0.25] Z>=0.02",
        ]
        yy = 220
        for line in info_lines:
            cv2.putText(canvas, line, (510, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 41, 59), 1, cv2.LINE_AA)
            yy += 38
        cv2.putText(canvas, "6-DOF Visual Grasp Closed-Loop System V1.0", (510, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 116, 139), 1)
        return canvas

    def _lerp(p1: tuple[int, int], p2: tuple[int, int], steps: int):
        for i in range(steps):
            t = i / max(1, steps - 1)
            yield (int(p1[0] + (p2[0] - p1[0]) * t), int(p1[1] + (p2[1] - p1[1]) * t))

    home_xy = (240, 340)
    drop_xy = (78, 355)

    # ---- ACT 1: Golden Path Smooth Pick & Place ----
    obj1 = (310, 175)
    box1 = (obj1[0] - 28, obj1[1] - 28, obj1[0] + 28, obj1[1] + 28)
    for pt in _lerp(home_xy, obj1, 20):
        writer.write(_draw_panel("ACT 1: GOLDEN PATH", "AUTO_GRASP -> Moving to red_block", (16, 140, 70), obj1, pt, False, box1, 0.97))
    for pt in _lerp(obj1, drop_xy, 24):
        writer.write(_draw_panel("ACT 1: GOLDEN PATH", "GRASPED -> Moving to SORT ZONE", (37, 99, 235), pt, pt, True, None, 0.97))
    for pt in _lerp(drop_xy, home_xy, 16):
        writer.write(_draw_panel("ACT 1: GOLDEN PATH", "SUCCESS -> Placed & Returning Home", (5, 150, 105), drop_xy, pt, False, None, 0.97))

    # ---- ACT 2: Fault Injection (Slip & Displaced!) -> 4-Step Self-Recovery ----
    obj2_before = (295, 195)
    obj2_after = (365, 245)  # 碰歪后的新位置！
    box2_before = (obj2_before[0] - 28, obj2_before[1] - 28, obj2_before[0] + 28, obj2_before[1] + 28)
    box2_after = (obj2_after[0] - 28, obj2_after[1] - 28, obj2_after[0] + 28, obj2_after[1] + 28)

    for pt in _lerp(home_xy, obj2_before, 18):
        writer.write(_draw_panel("ACT 2: FAULT & RECOVERY", "Attempt 1/3: Moving to red_block", (37, 99, 235), obj2_before, pt, False, box2_before, 0.96))
    # Simulate slip & bump displacement!
    for i in range(18):
        cur_obj = (int(obj2_before[0] + (obj2_after[0] - obj2_before[0]) * min(1.0, i / 10.0)),
                   int(obj2_before[1] + (obj2_after[1] - obj2_before[1]) * min(1.0, i / 10.0)))
        writer.write(_draw_panel("ACT 2: FAULT & RECOVERY", "FAULT: SLIP DETECTED! Trigger Recovery", (40, 40, 215), cur_obj, obj2_before, False, None, 0.0))
    # Retract to re-observe & re-plan!
    for pt in _lerp(obj2_before, home_xy, 16):
        writer.write(_draw_panel("ACT 2: FAULT & RECOVERY", "Step 2/4: Retract & Re-observe Table", (15, 130, 215), obj2_after, pt, False, box2_after, 0.95))
    # Attempt 2: Re-planned grasp at new position!
    for pt in _lerp(home_xy, obj2_after, 20):
        writer.write(_draw_panel("ACT 2: FAULT & RECOVERY", "Attempt 2/3: Re-planned New Pose!", (140, 60, 190), obj2_after, pt, False, box2_after, 0.95))
    for pt in _lerp(obj2_after, drop_xy, 24):
        writer.write(_draw_panel("ACT 2: FAULT & RECOVERY", "RECOVERED! Moving to SORT ZONE", (5, 150, 105), pt, pt, True, None, 0.95))
    for pt in _lerp(drop_xy, home_xy, 16):
        writer.write(_draw_panel("ACT 2: FAULT & RECOVERY", "SUCCESS_WITH_RECOVERY (2/3)", (5, 150, 105), drop_xy, pt, False, None, 0.95))

    writer.release()
    print(f"🎬 两段戏高清演示视频已录制完成：{out_mp4}")
    return out_mp4


if __name__ == "__main__":
    run_40_episode_benchmark()
    record_two_act_demo_video()
