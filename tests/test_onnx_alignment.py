"""Stage 2 自动化验收测试（对应 REQ-02）：
1. 检查 weights/best.onnx 存在且通过 onnx.checker 体检；
2. 检查 Stage 2 实测报告里 PyTorch vs ONNX 平均像素框误差 < 2.0 px 且最终 mAP50 > 0.85！
"""

import json
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parent.parent


def test_stage2_onnx_and_req02() -> None:
    onnx_path = ROOT / "weights" / "best.onnx"
    summary_path = ROOT / "outputs" / "stage2_eval_summary.json"
    assert onnx_path.exists(), f"未找到导出的 ONNX 模型：{onnx_path}"
    assert summary_path.exists(), f"未找到评估报告：{summary_path}"

    # 1. ONNX 图结构安检
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    # 2. 需求 REQ-02 量化红线验收
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    mean_px = summary["alignment_error_px"]["mean_px"]
    map50 = summary["final_mAP50"]
    assert mean_px < 2.0, f"PyTorch vs ONNX 精度对齐失败：{mean_px} px >= 2.0 px"
    assert map50 >= 0.85, f"验证集 mAP50 未达标：{map50:.3f} < 0.85"
    print(f"[PASS] ONNX 结构体检通过 | mAP@50={map50*100:.1f}% | 对齐平均误差={mean_px} px (<2.0 px)！")


if __name__ == "__main__":
    test_stage2_onnx_and_req02()
