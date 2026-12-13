"""多线程实时视频流检测引擎与队列压测模块（支持真实摄像头 / 视频文件 / 模拟相机）。

核心组件：
- SimulatedDesktopCamera：按稳定 FPS 节拍生成移动工件测试流（用于可复现的队列过载基准测试）
- VideoCaptureCamera：封装 OpenCV cv2.VideoCapture，支持 USB 摄像头（如 "0"）或实拍视频文件（.mp4）
- FifoFrameQueue：先进先出队列（推理落后于采帧时帧龄持续累积）
- LatestFrameSlot：容量为 1 的最新帧槽位（新帧直接覆盖旧帧，将端到端帧龄锁定在低延迟稳态）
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
from typing import Any

import cv2
import numpy as np

from src.config_loader import load_and_validate_config
from src.generate_desktop_dataset import _draw_object, _make_table_background
from src.onnx_detector import create_detector_from_config

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class FramePacket:
    """单帧图像与其采集时间戳（用于精确计算端到端帧龄 Frame Age）。"""

    frame_id: int
    image_bgr: np.ndarray
    captured_at: float


class SimulatedDesktopCamera:
    """模拟 30 FPS 俯拍桌面相机：输出缓慢移动的桌面工件用于确定性压测。"""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0, total_frames: int = 120) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.total_frames = total_frames
        self._rng = random.Random(7)
        self._np_rng = np.random.default_rng(7)
        self._base_bg = _make_table_background(self._rng, self._np_rng, width, height)
        self._idx = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= self.total_frames:
            return False, None
        frame = self.render_frame(self._idx)
        self._idx += 1
        return True, frame

    def render_frame(self, idx: int) -> np.ndarray:
        frame = self._base_bg.copy()
        dx = int(80 * np.sin(idx * 0.06))
        dy = int(45 * np.cos(idx * 0.05))
        _draw_object(frame, 0, 200 + dx, 180 + dy, 58, (idx * 2.0) % 180, random.Random(10))
        _draw_object(frame, 1, 440 - dx, 240 + dy // 2, 56, 0.0, random.Random(20))
        _draw_object(frame, 2, 320 + dx // 2, 350 - dy // 2, 54, (idx * 1.5) % 180, random.Random(30))
        return frame

    def release(self) -> None:
        return None


class VideoCaptureCamera:
    """基于 OpenCV cv2.VideoCapture 的真实相机或实拍视频流读取器。"""

    def __init__(
        self,
        source: str | int,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        max_frames: int = 0,
    ) -> None:
        self.raw_source = source
        cap_src: int | str = int(source) if isinstance(source, str) and source.isdigit() else source
        self.cap = cv2.VideoCapture(cap_src)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频源 {source!r}（请检查摄像头连接或视频文件路径）")
        if isinstance(cap_src, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        detected_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.fps = detected_fps if detected_fps > 1.0 else fps
        self.max_frames = max_frames
        self._count = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.max_frames > 0 and self._count >= self.max_frames:
            return False, None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None
        self._count += 1
        return True, frame

    def release(self) -> None:
        self.cap.release()


class FifoFrameQueue:
    """传统先进先出排队队列（不丢帧）。"""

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


class LatestFrameSlot:
    """容量为 1 的最新帧槽位：新帧覆盖未处理旧帧，彻底避免队列堆积与帧龄失控。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._closed = False

    def put(self, packet: FramePacket) -> None:
        with self._cond:
            self._latest = packet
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


def _build_camera(
    source: str,
    width: int,
    height: int,
    fps: float,
    total_frames: int,
) -> tuple[SimulatedDesktopCamera | VideoCaptureCamera, bool]:
    """根据 source 参数构建相机源，返回 (camera, pace_by_fps)。"""
    if source == "sim":
        return SimulatedDesktopCamera(width=width, height=height, fps=fps, total_frames=total_frames), True
    cam = VideoCaptureCamera(source=source, width=width, height=height, fps=fps, max_frames=total_frames)
    # 实拍视频文件按源 FPS 节奏模拟实时流；硬件摄像头本身由硬件阻塞供帧
    is_hardware = source.isdigit()
    return cam, (not is_hardware)


def run_stream_benchmark(
    mode: str | None = None,
    total_frames: int = 90,
    camera_fps: float | None = None,
    extra_delay_ms: float = 30.0,
    source: str = "sim",
    save_annotated_video: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """运行多线程实时视频流检测与帧龄统计，支持模拟相机、USB 摄像头及实拍视频文件。"""
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    queue_mode = mode if mode is not None else str(cfg["camera"]["queue_mode"])
    fps = float(camera_fps if camera_fps is not None else cfg["camera"]["fps"])
    width = int(cfg["camera"]["width_px"])
    height = int(cfg["camera"]["height_px"])

    detector = create_detector_from_config(cfg, ROOT)
    cam, pace_by_fps = _build_camera(source=source, width=width, height=height, fps=fps, total_frames=total_frames)
    effective_fps = cam.fps if hasattr(cam, "fps") else fps
    buffer: FifoFrameQueue | LatestFrameSlot = FifoFrameQueue() if queue_mode == "fifo" else LatestFrameSlot()
    producer_error: list[BaseException] = []
    produced_count = 0

    def _camera_producer() -> None:
        nonlocal produced_count
        interval = 1.0 / max(effective_fps, 1.0)
        next_t = time.perf_counter()
        try:
            fid = 0
            while True:
                if pace_by_fps:
                    now = time.perf_counter()
                    if next_t > now:
                        time.sleep(next_t - now)
                ok, img = cam.read()
                if not ok or img is None:
                    break
                buffer.put(FramePacket(frame_id=fid, image_bgr=img, captured_at=time.perf_counter()))
                fid += 1
                produced_count = fid
                next_t += interval
        except BaseException as exc:
            producer_error.append(exc)
        finally:
            cam.release()
            buffer.close()

    t_cam = threading.Thread(target=_camera_producer, name="camera-producer", daemon=True)
    t_cam.start()

    frame_ids: list[int] = []
    frame_ages_ms: list[float] = []
    pre_ms_list, infer_ms_list, post_ms_list = [], [], []
    last_fid = -1
    dropped_frames = 0
    writer: cv2.VideoWriter | None = None
    t_start = time.perf_counter()

    while True:
        pkt = buffer.get(last_frame_id=last_fid, timeout=2.0)
        if producer_error:
            raise producer_error[0]
        if pkt is None:
            break

        if queue_mode == "latest" and last_fid >= 0:
            dropped_frames += max(0, pkt.frame_id - last_fid - 1)
        last_fid = pkt.frame_id

        res = detector.detect(pkt.image_bgr)
        if extra_delay_ms > 0:
            time.sleep(extra_delay_ms / 1000.0)

        finished_at = time.perf_counter()
        age_ms = (finished_at - pkt.captured_at) * 1000.0

        frame_ids.append(pkt.frame_id)
        frame_ages_ms.append(age_ms)
        pre_ms_list.append(res.preprocess_ms)
        infer_ms_list.append(res.inference_ms)
        post_ms_list.append(res.postprocess_ms)

        if save_annotated_video is not None:
            vis = pkt.image_bgr.copy()
            for det in res.detections:
                x1, y1, x2, y2 = map(int, det.box_xyxy)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (16, 185, 80), 2)
                cv2.putText(
                    vis,
                    f"{det.class_name} {det.conf:.2f}",
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (16, 185, 80),
                    2,
                )
            cv2.putText(
                vis,
                f"Mode={queue_mode.upper()} | Infer={res.inference_ms:.1f}ms | Age={age_ms:.1f}ms",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 220, 255),
                2,
            )
            if writer is None:
                out_path = Path(save_annotated_video)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                vh, vw = vis.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), min(effective_fps, 30.0), (vw, vh))
            writer.write(vis)

        if verbose and (len(frame_ids) == 1 or len(frame_ids) % 15 == 0):
            print(
                f"[{queue_mode.upper():6s}] 第 {len(frame_ids):3d} 帧 | 源帧号={pkt.frame_id:3d} | "
                f"检出={len(res.detections)}个 | 推理={res.inference_ms:5.1f}ms | "
                f"帧龄(延迟)={age_ms:7.1f}ms | 已主动丢旧帧={dropped_frames}"
            )

    t_cam.join(timeout=3.0)
    if writer is not None:
        writer.release()

    elapsed = time.perf_counter() - t_start
    if not frame_ages_ms:
        raise RuntimeError(f"未能从视频源 {source!r} 读取到任何有效帧！")
    ages = np.asarray(frame_ages_ms, dtype=np.float64)

    summary = {
        "mode": queue_mode,
        "source": source,
        "detector_backend": cfg["detector"]["backend"],
        "camera_fps": round(effective_fps, 1),
        "extra_delay_ms": extra_delay_ms,
        "total_source_frames": produced_count,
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
        f"\n📊 [{queue_mode.upper()} 总结] 源={source} | 处理={summary['processed_frames']}/{produced_count} 帧 | "
        f"丢旧帧={dropped_frames} | 帧龄 P50={summary['frame_age_ms']['p50']} ms | "
        f"P95={summary['frame_age_ms']['p95']} ms | 最大延迟={summary['frame_age_ms']['max']} ms\n"
    )
    return summary


def compare_and_plot(total_frames: int = 90, extra_delay_ms: float = 30.0, source: str = "sim") -> None:
    """对比 FIFO 与 Latest 两种队列策略，输出 JSON 指标与对比图表。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    print("=" * 70)
    print("▶ 正在对比压测 1/2：FIFO 队列（不丢帧，观察过载帧龄累积）")
    print("=" * 70)
    res_fifo = run_stream_benchmark(mode="fifo", total_frames=total_frames, extra_delay_ms=extra_delay_ms, source=source)

    print("=" * 70)
    print("▶ 正在对比压测 2/2：Latest 最新帧槽位（丢旧保新，观察稳态低延迟）")
    print("=" * 70)
    res_latest = run_stream_benchmark(mode="latest", total_frames=total_frames, extra_delay_ms=extra_delay_ms, source=source)

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3_queue_compare.json").write_text(
        json.dumps({"fifo": res_fifo, "latest": res_latest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#F8FAFC")

    ax1.set_facecolor("#FFFFFF")
    ax1.plot(
        res_fifo["trace_frame_ids"],
        res_fifo["trace_ages_ms"],
        "-o",
        color="#DC2626",
        lw=2.3,
        ms=3.5,
        label=f"FIFO 排队不丢帧（P95 = {res_fifo['frame_age_ms']['p95']:.0f} ms）",
    )
    ax1.plot(
        res_latest["trace_frame_ids"],
        res_latest["trace_ages_ms"],
        "-s",
        color="#059669",
        lw=2.5,
        ms=4.0,
        label=f"Latest 丢旧保新（P95 = {res_latest['frame_age_ms']['p95']:.0f} ms）",
    )
    ax1.set_title("① 过载实时流帧龄（画面延迟）变化曲线", fontsize=12.0, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlabel("相机源帧编号（30 FPS 实时吐帧）", fontsize=10.0, color="#334155")
    ax1.set_ylabel("帧龄 Frame Age (ms)", fontsize=10.0, color="#334155")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9.0, frameon=True, facecolor="#F8FAFC")

    ax2.set_facecolor("#FFFFFF")
    sb = res_latest["stage_breakdown_ms"]
    stages = ["预处理\n(Letterbox)", "ONNX 推理\n(CPU)", "后处理\n(NMS+还原)", "模拟负载\n(过载注入)"]
    vals = [sb["preprocess_mean"], sb["inference_mean"], sb["postprocess_mean"], sb["extra_load_ms"]]
    cols = ["#3B82F6", "#10B981", "#8B5CF6", "#F59E0B"]
    bars = ax2.bar(stages, vals, color=cols, width=0.52)
    for b in bars:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}ms", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.set_title("② 单帧处理各阶段平均耗时拆解", fontsize=12.0, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylabel("耗时 (ms)", fontsize=10.0, color="#334155")
    ax2.set_ylim(0, max(vals) * 1.28)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    ratio = res_fifo["frame_age_ms"]["p95"] / max(res_latest["frame_age_ms"]["p95"], 1.0)
    fig.suptitle(
        f"实时视频流队列对比报告：FIFO vs Latest（P95 帧龄降幅 {ratio:.1f}x）",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = out_dir / "stage3_queue_compare.png"
    plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ 对比压测图已保存：{out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="多线程实时视频流检测与队列压测（支持模拟流 / USB 摄像头 / 视频文件）")
    parser.add_argument("--mode", choices=["fifo", "latest"], default=None, help="队列模式（默认读取 sim_v1.yaml）")
    parser.add_argument("--source", type=str, default="sim", help='视频源："sim" 模拟流、"0" USB 摄像头，或 .mp4 视频路径')
    parser.add_argument("--frames", type=int, default=90, help="最大处理源帧数（0 表示读完整段视频）")
    parser.add_argument("--extra-delay-ms", type=float, default=30.0, help="额外模拟负载耗时(ms)，设为 0 关闭过载注入")
    parser.add_argument("--save-video", type=str, default=None, help="可选：保存带实时检测框的标注视频路径")
    parser.add_argument("--compare", action="store_true", help="一键跑完 FIFO 和 Latest 两组对比并出图")
    args = parser.parse_args()

    if args.compare:
        compare_and_plot(total_frames=args.frames, extra_delay_ms=args.extra_delay_ms, source=args.source)
    else:
        run_stream_benchmark(
            mode=args.mode,
            total_frames=args.frames,
            extra_delay_ms=args.extra_delay_ms,
            source=args.source,
            save_annotated_video=args.save_video,
        )


if __name__ == "__main__":
    main()
