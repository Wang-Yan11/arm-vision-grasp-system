"""Stage 5 自动化验收测试（对应需求 REQ-05）：
1. 验证王同学亲手写的置信度三段路由逻辑（高/中/低 3 个区间）100% 精准；
2. 验证正常黄金路径 1 次成功；
3. 验证物体抓空滑落后，行为树能通过重拍重算坐标在第 2 次自救成功；
4. 验证摄像头断流黑屏时，在 max_retries=3 次后安全停机并自动落盘完整故障证据包（截图+JSON）！
"""

from pathlib import Path

from src.atomic_skills import route_by_confidence
from src.grasp_behavior_tree import run_grasp_task_bt


def test_confidence_three_way_routing() -> None:
    assert route_by_confidence(0.92, 0.40, 0.75) == "AUTO_GRASP"
    assert route_by_confidence(0.58, 0.40, 0.75) == "HUMAN_REVIEW"
    assert route_by_confidence(0.25, 0.40, 0.75) == "RETRY_OBSERVE"
    print("[PASS] 置信度三段路由（高自动 / 中复核 / 低重试）全部精准！")


def test_behavior_tree_recovery_and_evidence() -> None:
    r_ok = run_grasp_task_bt("normal", verbose=False)
    assert r_ok["status"] == "SUCCESS" and r_ok["attempts_used"] == 1
    print("[PASS] 黄金路径 normal 场景 1 次丝滑抓取成功！")

    r_rec = run_grasp_task_bt("slip_recover", verbose=False)
    assert r_rec["status"] == "SUCCESS_WITH_RECOVERY" and r_rec["attempts_used"] == 2
    print("[PASS] 故障注入 slip_recover：第 1 次抓空滑落后，重拍重算坐标在第 2 次自救成功！")

    r_rev = run_grasp_task_bt("low_conf_review", verbose=False)
    assert r_rev["status"] == "SENT_TO_HUMAN_REVIEW" and r_rev["evidence_dir"] is not None
    print("[PASS] 中置信度目标安全降级至人工复核队列，且已保存现场证据！")

    r_blk = run_grasp_task_bt("camera_blackout", verbose=False)
    assert r_blk["status"] == "FAILED_ESCALATED_TO_HUMAN" and r_blk["attempts_used"] == 3
    ev_dir = Path(r_blk["evidence_dir"])
    assert (ev_dir / "scene_frame.jpg").exists() and (ev_dir / "evidence_report.json").exists()
    print(f"[PASS] 摄像头黑屏断流重试 3 次后安全停机，自动生成完整证据包：{ev_dir.name}！")


if __name__ == "__main__":
    test_confidence_three_way_routing()
    test_behavior_tree_recovery_and_evidence()
    print("\n🎉 Stage 5 行为树、三段路由与故障自救验收全部通过！")
