"""Stage 3 自动化验收测试（对应需求 REQ-03）：
1. 验证 LatestFrameSlot 新帧确实覆盖旧帧；
2. 验证在过载条件下，Latest 模式的 P95 帧龄远远小于 FIFO 模式！
"""

from src.realtime_stream import FramePacket, LatestFrameSlot, run_stream_benchmark
import numpy as np


def test_latest_slot_overwrites_old_frame() -> None:
    slot = LatestFrameSlot()
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    slot.put(FramePacket(frame_id=0, image_bgr=dummy, captured_at=1.0))
    slot.put(FramePacket(frame_id=1, image_bgr=dummy, captured_at=2.0))
    slot.put(FramePacket(frame_id=2, image_bgr=dummy, captured_at=3.0))
    got = slot.get(last_frame_id=-1, timeout=0.5)
    assert got is not None and got.frame_id == 2, f"期望拿到最新帧 2，实际拿到 {got}"
    print("[PASS] LatestFrameSlot 正确丢弃旧帧 0/1，直接返回最新帧 2！")


def test_latest_beats_fifo_under_overload() -> None:
    fifo_res = run_stream_benchmark(mode="fifo", total_frames=45, extra_delay_ms=30.0, verbose=False)
    latest_res = run_stream_benchmark(mode="latest", total_frames=45, extra_delay_ms=30.0, verbose=False)
    fifo_p95 = fifo_res["frame_age_ms"]["p95"]
    latest_p95 = latest_res["frame_age_ms"]["p95"]
    assert latest_p95 < fifo_p95 * 0.4, f"期望 Latest P95({latest_p95}) 远小于 FIFO P95({fifo_p95})"
    assert latest_res["dropped_frames"] > 0, "过载时 Latest 应该主动丢弃过期旧帧"
    print(f"[PASS] REQ-03 验收通过：过载下 Latest P95={latest_p95} ms << FIFO P95={fifo_p95} ms（主动丢旧帧 {latest_res['dropped_frames']} 帧）！")


if __name__ == "__main__":
    test_latest_slot_overwrites_old_frame()
    test_latest_beats_fifo_under_overload()
    print("\n🎉 Stage 3 全部自动化测试通过！")
