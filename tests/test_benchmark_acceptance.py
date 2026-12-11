"""Stage 7 最终验收测试（覆盖需求 REQ-06 与 40 轮 Benchmark 及视频交付检查）。"""

import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent


def test_stage7_benchmark_and_demo_video() -> None:
    summary_path = ROOT / "outputs" / "stage7_benchmark_summary.json"
    report_png = ROOT / "outputs" / "stage7_benchmark_report.png"
    demo_mp4 = ROOT / "outputs" / "demo_two_acts_grasp.mp4"

    assert summary_path.exists(), f"未找到 40 轮 Benchmark 结果：{summary_path}"
    assert report_png.exists(), f"未找到 Benchmark 验收图表：{report_png}"
    assert demo_mp4.exists(), f"未找到两段戏演示视频：{demo_mp4}"

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["total_episodes"] == 40
    assert s["total_grasp_success_rate_pct"] > s["first_try_success_rate_pct"], "行为树自救应明显提升总抓取成功率！"
    assert s["safe_handling_rate_pct"] >= 85.0

    cap = cv2.VideoCapture(str(demo_mp4))
    assert cap.isOpened(), "演示视频无法打开！"
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert frames >= 100, f"演示视频帧数不足：{frames}"

    print(
        f"[PASS] 40 轮 Benchmark 验收通过：单次成功率={s['first_try_success_rate_pct']}% -> "
        f"加自救总成功率={s['total_grasp_success_rate_pct']}% (+{s['recovery_gain_pct']}%) | "
        f"安全处置率={s['safe_handling_rate_pct']}%"
    )
    print(f"[PASS] 两段戏演示视频校验通过：{demo_mp4.name}（共 {frames} 帧，可直接放进面试 PPT/作品集！）")


if __name__ == "__main__":
    test_stage7_benchmark_and_demo_video()
    print("\n🎉 Stage 7 最终验收全部通过！")
