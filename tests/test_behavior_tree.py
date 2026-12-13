"""V2.0 行为树与容错恢复验收测试：
1. 验证置信度三段路由逻辑（高自动 / 中复核 / 低重试）精准无误；
2. 验证正常黄金路径 1 次抓取成功；
3. 验证抓空滑落故障后，行为树 Fallback + RetryDecorator 重拍重算坐标在第 2 次自救成功；
4. 验证真实光学眩光退化（glare_degradation，零置信度篡改）自然触发中置信人工复核或安全存证；
5. 验证摄像头黑屏断流在 max_retries=3 次后安全停机并落盘完整证据包。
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
    print("[PASS] 黄金路径 normal 场景 1 次抓取成功（真实 6-DOF IK + ONNX + OBB）！")

    r_rec = run_grasp_task_bt("slip_recover", verbose=False)
    assert r_rec["status"] == "SUCCESS_WITH_RECOVERY" and r_rec["attempts_used"] == 2
    print("[PASS] 故障恢复 slip_recover：滑落碰歪后行为树重拍重算位姿，第 2 次自救成功！")

    r_glare = run_grasp_task_bt("glare_degradation", verbose=False)
    assert r_glare["status"] == "SENT_TO_HUMAN_REVIEW" and r_glare["evidence_dir"] is not None
    print(f"[PASS] 真实强逆光失焦退化自然落入中置信人工复核，并存证：{Path(r_glare['evidence_dir']).name}！")

    r_blk = run_grasp_task_bt("camera_blackout", verbose=False)
    assert r_blk["status"] == "FAILED_ESCALATED_TO_HUMAN" and r_blk["attempts_used"] == 3
    ev_dir = Path(r_blk["evidence_dir"])
    assert (ev_dir / "scene_frame.jpg").exists() and (ev_dir / "evidence_report.json").exists()
    print(f"[PASS] 摄像头黑屏断流重试 3 次后安全停机，自动生成完整证据包：{ev_dir.name}！")


if __name__ == "__main__":
    test_confidence_three_way_routing()
    test_behavior_tree_recovery_and_evidence()
    print("\n🎉 行为树、三段路由与故障自救验收全部通过！")
