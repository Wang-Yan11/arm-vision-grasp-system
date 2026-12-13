"""真实桌面实拍模型（茶包/耳机盒/透明喷雾瓶/遥控器）实时摄像头或视频流检测与抓取角预览工具。

使用方式：
  - 笔记本实时摄像头：python tools/live_real_desk_demo.py --source 0
  - 手机实拍测试视频：python tools/live_real_desk_demo.py --source path/to/desk_video.mp4 --save outputs/demo_real_desk_live.mp4
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grasp_pose_estimator import estimate_grasp_orientation
from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
from src.onnx_detector import OnnxWorkpieceDetector

REAL_CLASSES = ["tea_pack", "earbud_case", "spray_bottle", "remote_control"]
PALETTE = [(40, 45, 225), (220, 120, 30), (40, 175, 65), (20, 175, 235)]


def run_live_real_desk_demo(
    source: str = "0",
    weights: Path = ROOT / "weights" / "real_desk_best.onnx",
    conf: float = 0.40,
    save_path: Path | None = None,
) -> None:
    detector = OnnxWorkpieceDetector(weights, input_size=640, conf_thresh=conf, iou_thresh=0.60, class_names=REAL_CLASSES)
    calib_file = ROOT / "configs" / "hand_eye_calib.yaml"
    calibrator = PlanarHandEyeCalibrator.load(calib_file) if calib_file.exists() else build_default_sim_calibration()[0]

    cap_src: int | str = int(source) if source.isdigit() else source
    if isinstance(cap_src, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(cap_src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cap_src)
    else:
        cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源 {source!r}（请检查笔记本摄像头权限或视频路径）")

    writer: cv2.VideoWriter | None = None
    win = "V2.0 Real-Desk ONNX + 2D Grasp Yaw Live Demo (Press q to Quit)"
    print(f"📷 启动实拍桌面 ONNX 实时推理演示（模型={weights.name}，按 q 退出）...")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            res = detector.detect(frame)
            vis = frame.copy()
            for det in res.detections:
                x1, y1, x2, y2 = map(int, det.box_xyxy)
                col = PALETTE[det.class_id % len(PALETTE)]
                orient = estimate_grasp_orientation(frame, det.box_xyxy)
                rx, ry, _ = calibrator.pixel_to_robot(*det.center_uv)

                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                pts = np.round(orient.obb_points).astype(np.int32)
                cv2.polylines(vis, [pts], True, (0, 215, 255), 2)
                cx, cy = int(round(orient.center_uv[0])), int(round(orient.center_uv[1]))
                dx = int(round(28 * math.cos(orient.yaw_rad)))
                dy = int(round(28 * math.sin(orient.yaw_rad)))
                cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 140, 255), 3)

                lbl = f"{det.class_name} {det.conf:.2f} | yaw={math.degrees(orient.yaw_rad):+.0f}deg | ({rx:.2f},{ry:+.2f})m"
                cv2.putText(vis, lbl, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (42, 23, 15), -1)
            cv2.putText(
                vis,
                f"Real-Desk ONNX (CPU {res.inference_ms:.1f} ms) | Detected: {len(res.detections)} | [s]=Snap [q]=Quit",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (248, 189, 56),
                2,
                cv2.LINE_AA,
            )

            if save_path is not None:
                if writer is None:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = fps if fps > 1.0 else 20.0
                    writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 30.0), (vis.shape[1], vis.shape[0]))
                writer.write(vis)

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                snap = ROOT / "outputs" / f"real_desk_live_snap_{int(time.time()) % 10000}.jpg"
                snap.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(snap), vis)
                print(f"📸 已保存实时抓拍图：{snap}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="真实桌面 4 类物体 ONNX + OBB 抓取角实时演示")
    parser.add_argument("--source", type=str, default="0", help='"0" 笔记本摄像头 或 .mp4 实拍视频路径')
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--save", type=str, default=None, help="可选：录制标注输出视频路径")
    args = parser.parse_args()
    run_live_real_desk_demo(args.source, conf=args.conf, save_path=Path(args.save) if args.save else None)


if __name__ == "__main__":
    main()
