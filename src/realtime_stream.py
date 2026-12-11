"""Stage 3 积木 2：多线程实时视频流检测引擎与队列压测对比（对应需求 REQ-03）。

本文件结构（帮你标清“固定架子”与“核心逻辑”）：
- [固定架子] SimulatedDesktopCamera：按严格 30 FPS 节拍吐出移动工件桌面画面（不靠外部摄像头也能精准压测！）
- [核心逻辑 1] FifoFrameQueue：先进先出排队（相机比推理快时，旧帧越积越多 -> 帧龄爆炸！）
- [核心逻辑 2] LatestFrameSlot：容量为 1 的最新帧槽位（★ 第 103 行留给王同学亲手补全那 1 行核心代码！）
- [总装配线] run_stream_benchmark()：拉起独立“相机采集线程” + 主线程“ONNX 推理消费”，记录帧龄 P50/P95 并画对比图！
"""

from __future__ import annotations

import argparse
import json
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config_loader import load_and_validate_config
from src.generate_desktop_dataset import _draw_object, _make_table_background
from src.onnx_detector import OnnxWorkpieceDetector

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class FramePacket:
    """一帧画面及其诞生时刻（用来精确算“帧龄 Frame Age”！）。"""

    frame_id: int
    image_bgr: np.ndarray
    captured_at: float  # 相机拍下这一帧的精确时间戳（秒）


# ==============================================================================
# [固定架子] 模拟 30 FPS 俯拍实验桌实时相机（按真实 33.3 ms 节拍吐帧）
# ==============================================================================
class SimulatedDesktopCamera:
    """模拟 30 FPS 桌面相机：桌面上有 3 个工件在缓慢移动，方便观察实时检测效果。"""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0, total_frames: int = 120) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.total_frames = total_frames
        self._rng = random.Random(7)
        self._np_rng = np.random.default_rng(7)
        self._base_bg = _make_table_background(self._rng, self._np_rng, width, height)

    def render_frame(self, idx: int) -> np.ndarray:
        frame = self._base_bg.copy()
        # 3 个工件沿桌面缓慢移动，模拟传送带/手推工件场景
        dx = int(80 * np.sin(idx * 0.06))
        dy = int(45 * np.cos(idx * 0.05))
        _draw_object(frame, 0, 200 + dx, 180 + dy, 58, (idx * 2.0) % 180, random.Random(10))
        _draw_object(frame, 1, 440 - dx, 240 + dy // 2, 56, 0.0, random.Random(20))
        _draw_object(frame, 2, 320 + dx // 2, 350 - dy // 2, 54, (idx * 1.5) % 180, random.Random(30))
        return frame


# ==============================================================================
# [核心逻辑 1] FIFO 先进先出队列（不丢帧：推理跟不上时，旧画面在队列里越堆越高！）
# ==============================================================================
class FifoFrameQueue:
    """传统先进先出排队队列。"""

    def __init__(self) -> None:
        self._q: queue.Queue[FramePacket | None] = queue.Queue()

    def put(self, packet: FramePacket) -> None:
        self._q.put(packet)

    def close(self) -> None:
        self._q.put(None)

    def get(self, last_frame_id: int = -1, timeout: float = 1.0) -> FramePacket | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None


# ==============================================================================
# [核心逻辑 2] Latest 最新帧槽位（容量永远为 1，新帧直接覆盖还没来得及算的旧帧！）
# ==============================================================================
class LatestFrameSlot:
    """容量为 1 的最新帧槽位：彻底防止画面积压、把帧龄锁死在低水平！"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._closed = False

    def put(self, packet: FramePacket) -> None:
        with self._cond:
            # ==================================================================
            # 【王同学动手区】：把下面这行 raise 删掉，换成 1 行核心代码！
            # 提示：还记得 Stage 0 拆 chp18-4 看到的吗？
            #       直接把新来的 packet 覆盖存进 self._latest 里！
            #       （就是：self._latest = packet）
            # ==================================================================
            self._latest=packet
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def get(self, last_frame_id: int = -1, timeout: float = 1.0) -> FramePacket | None:
        with self._cond:
            ready = self._cond.wait_for(
                lambda: (self._latest is not None and self._latest.frame_id > last_frame_id) or self._closed,
                timeout=timeout,
            )
            if not ready or self._latest is None or self._latest.frame_id <= last_frame_id:
                return None
            return self._latest


# ==============================================================================
# [总装配线] 启动相机采集线程 + 主线程 ONNX 推理，统计每一帧的帧龄与耗时
# ==============================================================================
def run_stream_benchmark(
    mode: str = "fifo",
    total_frames: int = 90,
    camera_fps: float = 30.0,
    extra_delay_ms: float = 30.0,
    verbose: bool = True,
) -> dict:
    """运行单次实时视频流压测，返回完整指标字典（含每一帧的帧龄轨迹）。"""
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    detector = OnnxWorkpieceDetector(
        onnx_path=ROOT / cfg["detector"]["weights_path"],
        input_size=int(cfg["detector"]["input_size_px"]),
        conf_thresh=float(cfg["detector"]["conf_threshold"]),
        iou_thresh=float(cfg["detector"]["iou_threshold"]),
    )
    cam = SimulatedDesktopCamera(fps=camera_fps, total_frames=total_frames)
    buffer = FifoFrameQueue() if mode == "fifo" else LatestFrameSlot()
    producer_error: list[BaseException] = []

    def _camera_producer() -> None:
        """独立后台线程：严格按 30 FPS（每 33.3 ms）节拍往队列塞新照片。"""
        interval = 1.0 / camera_fps
        next_t = time.perf_counter()
        try:
            for fid in range(total_frames):
                now = time.perf_counter()
                if next_t > now:
                    time.sleep(next_t - now)
                img = cam.render_frame(fid)
                buffer.put(FramePacket(frame_id=fid, image_bgr=img, captured_at=time.perf_counter()))
                next_t += interval
        except BaseException as exc:
            producer_error.append(exc)
        finally:
            buffer.close()

    t_cam = threading.Thread(target=_camera_producer, name="camera-producer", daemon=True)
    t_cam.start()

    frame_ids: list[int] = []
    frame_ages_ms: list[float] = []
    pre_ms_list, infer_ms_list, post_ms_list = [], [], []
    last_fid = -1
    dropped_frames = 0
    t_start = time.perf_counter()

    while True:
        pkt = buffer.get(last_frame_id=last_fid, timeout=1.5)
        if producer_error:
            raise producer_error[0]
        if pkt is None:
            break

        if mode == "latest" and last_fid >= 0:
            dropped_frames += max(0, pkt.frame_id - last_fid - 1)
        last_fid = pkt.frame_id

        # 真实 ONNX 推理
        res = detector.detect(pkt.image_bgr)
        # 可选：模拟虚拟机/工控机后台有额外业务负载（让总耗时 > 33.3 ms，触发真实过载！）
        if extra_delay_ms > 0:
            time.sleep(extra_delay_ms / 1000.0)

        finished_at = time.perf_counter()
        age_ms = (finished_at - pkt.captured_at) * 1000.0

        frame_ids.append(pkt.frame_id)
        frame_ages_ms.append(age_ms)
        pre_ms_list.append(res.preprocess_ms)
        infer_ms_list.append(res.inference_ms)
        post_ms_list.append(res.postprocess_ms)

        if verbose and (len(frame_ids) == 1 or len(frame_ids) % 15 == 0):
            print(
                f"[{mode.upper():6s}] 第 {len(frame_ids):3d} 帧 | 源帧号={pkt.frame_id:3d} | "
                f"检出={len(res.detections)}个 | 推理={res.inference_ms:5.1f}ms | "
                f"帧龄(延迟)={age_ms:7.1f}ms | 已主动丢旧帧={dropped_frames}"
            )

    t_cam.join(timeout=2.0)
    elapsed = time.perf_counter() - t_start
    ages = np.asarray(frame_ages_ms, dtype=np.float64)

    summary = {
        "mode": mode,
        "camera_fps": camera_fps,
        "extra_delay_ms": extra_delay_ms,
        "total_source_frames": total_frames,
        "processed_frames": len(frame_ids),
        "dropped_frames": dropped_frames,
        "elapsed_sec": round(elapsed, 2),
        "effective_fps": round(len(frame_ids) / max(elapsed, 1e-6), 1),
        "frame_age_ms": {
            "p50": round(float(np.percentile(ages, 50)), 1),
            "p95": round(float(np.percentile(ages, 95)), 1),
            "max": round(float(ages.max()), 1),
        },
        "stage_breakdown_ms": {
            "preprocess_mean": round(float(np.mean(pre_ms_list)), 2),
            "inference_mean": round(float(np.mean(infer_ms_list)), 2),
            "postprocess_mean": round(float(np.mean(post_ms_list)), 2),
            "extra_load_ms": extra_delay_ms,
        },
        "trace_frame_ids": frame_ids,
        "trace_ages_ms": [round(x, 1) for x in frame_ages_ms],
    }
    print(
        f"\n📊 [{mode.upper()} 总结] 处理={summary['processed_frames']}/{total_frames} 帧 | "
        f"丢旧帧={dropped_frames} | 帧龄 P50={summary['frame_age_ms']['p50']} ms | "
        f"P95={summary['frame_age_ms']['p95']} ms | 最大延迟={summary['frame_age_ms']['max']} ms\n"
    )
    return summary


def compare_and_plot(total_frames: int = 90, extra_delay_ms: float = 30.0) -> None:
    """一键对比 FIFO 与 Latest 两种队列，保存 JSON 报告和高清对比图！"""
    print("=" * 70)
    print("▶ 正在对比压测 1/2：FIFO 队列（不丢帧，观察帧龄如何雪崩！）")
    print("=" * 70)
    res_fifo = run_stream_benchmark(mode="fifo", total_frames=total_frames, extra_delay_ms=extra_delay_ms)

    print("=" * 70)
    print("▶ 正在对比压测 2/2：Latest 最新帧槽位（丢旧保新，观察帧龄如何稳如泰山！）")
    print("=" * 70)
    res_latest = run_stream_benchmark(mode="latest", total_frames=total_frames, extra_delay_ms=extra_delay_ms)

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3_queue_compare.json").write_text(
        json.dumps({"fifo": res_fifo, "latest": res_latest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 画双子图对比报告
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#F8FAFC")

    ax1.set_facecolor("#FFFFFF")
    ax1.plot(res_fifo["trace_frame_ids"], res_fifo["trace_ages_ms"], "-o", color="#DC2626", lw=2.3, ms=3.5,
             label=f"FIFO 排队不丢帧（P95 = {res_fifo['frame_age_ms']['p95']:.0f} ms，延迟雪崩！）")
    ax1.plot(res_latest["trace_frame_ids"], res_latest["trace_ages_ms"], "-s", color="#059669", lw=2.5, ms=4.0,
             label=f"Latest 丢旧保新（P95 = {res_latest['frame_age_ms']['p95']:.0f} ms，稳如泰山！）")
    ax1.set_title("① 过载实时流【帧龄（画面延迟）】随时间变化曲线", fontsize=12.0, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlabel("相机源帧编号（30 FPS 实时吐帧）", fontsize=10.0, color="#334155")
    ax1.set_ylabel("帧龄 Frame Age (ms，越低越实时)", fontsize=10.0, color="#334155")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9.0, frameon=True, facecolor="#F8FAFC")

    # Right: Breakdown stacked / bar chart of processing stages + P95 bar
    ax2.set_facecolor("#FFFFFF")
    sb = res_latest["stage_breakdown_ms"]
    stages = ["预处理\n(Letterbox)", "ONNX 推理\n(CPU)", "后处理\n(NMS+还原)", "模拟负载\n(过载注入)"]
    vals = [sb["preprocess_mean"], sb["inference_mean"], sb["postprocess_mean"], sb["extra_load_ms"]]
    cols = ["#3B82F6", "#10B981", "#8B5CF6", "#F59E0B"]
    bars = ax2.bar(stages, vals, color=cols, width=0.52)
    for b in bars:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}ms", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.set_title("② 单帧处理各阶段平均耗时拆解（定位瓶颈！）", fontsize=12.0, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylabel("耗时 (ms)", fontsize=10.0, color="#334155")
    ax2.set_ylim(0, max(vals) * 1.28)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Stage 3 实测验收报告（REQ-03）：FIFO 延迟雪崩 vs Latest 稳态低延迟（降幅 {res_fifo['frame_age_ms']['p95']/max(res_latest['frame_age_ms']['p95'],1):.1f}x！）",
        fontsize=14.0, fontweight="bold", color="#0F172A", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = out_dir / "stage3_queue_compare.png"
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ 对比压测图已保存：{out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 多线程实时视频流检测与队列压测")
    parser.add_argument("--mode", choices=["fifo", "latest"], default="fifo", help="队列模式：fifo 或 latest")
    parser.add_argument("--frames", type=int, default=90, help="模拟相机总帧数（默认 90 帧 = 3 秒）")
    parser.add_argument("--extra-delay-ms", type=float, default=30.0, help="额外模拟负载耗时(ms)，用来触发过载对比")
    parser.add_argument("--compare", action="store_true", help="一键跑完 FIFO 和 Latest 两组对比并出图")
    args = parser.parse_args()

    if args.compare:
        compare_and_plot(total_frames=args.frames, extra_delay_ms=args.extra_delay_ms)
    else:
        run_stream_benchmark(mode=args.mode, total_frames=args.frames, extra_delay_ms=args.extra_delay_ms)


if __name__ == "__main__":
    main()
