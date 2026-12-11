"""Stage 3 积木 1：独立可复用的 ONNX 桌面工件检测器。

作用（大白话）：
把 Stage 2 导出并验证通过的 weights/best.onnx 封装成一个干净的“视觉识别零件”，
以后 Stage 3 实时流、Stage 4 坐标标定、Stage 5 行为树、Stage 6 ROS 2 节点
都可以直接一行 import 拿来用！
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.generate_desktop_dataset import CLASS_NAMES
from src.train_and_export import decode_onnx_output, letterbox_preprocess


@dataclass(frozen=True)
class Detection:
    """单个被认出来的桌面工件（标准快递盒，方便下游标定和机械臂读取）。"""

    class_id: int
    class_name: str
    conf: float
    box_xyxy: tuple[float, float, float, float]
    center_uv: tuple[float, float]  # 目标框中心像素坐标 (u, v)，给 Stage 4 算机械臂坐标用！


@dataclass(frozen=True)
class FrameInferenceResult:
    """一整帧的识别结果 + 三段精细耗时（ms）。"""

    detections: list[Detection]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class OnnxWorkpieceDetector:
    """基于 ONNX Runtime 的桌面 4 类工件实时检测器（纯 CPU 即可稳跑 30+ FPS）。"""

    def __init__(
        self,
        onnx_path: str | Path,
        input_size: int = 640,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.65,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"找不到 ONNX 权重文件：{self.onnx_path}，请先完成 Stage 2 导出！")

        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        # 预热 2 帧，消除冷启动毛刺
        dummy = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
        for _ in range(2):
            self.session.run(None, {self.input_name: dummy})

    def detect(self, frame_bgr: np.ndarray) -> FrameInferenceResult:
        """输入 OpenCV BGR 图像，输出检测结果列表与 3 段耗时（毫秒）。"""
        h, w = frame_bgr.shape[:2]

        # ① 预处理：BGR->RGB + Letterbox 补灰边 + 归一化
        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = letterbox_preprocess(frame_bgr, self.input_size)
        t1 = time.perf_counter()

        # ② ONNX 引擎前向推理
        raw_out = self.session.run(None, {self.input_name: tensor})[0]
        t2 = time.perf_counter()

        # ③ 后处理：conf 过滤 + NMS 去重 + 还原原图坐标
        boxes, scores, cls_ids = decode_onnx_output(
            raw_out, self.conf_thresh, self.iou_thresh, scale, pad_x, pad_y, w, h
        )
        t3 = time.perf_counter()

        dets: list[Detection] = []
        for box, sc, cid in zip(boxes, scores, cls_ids):
            x1, y1, x2, y2 = map(float, box)
            u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            cname = CLASS_NAMES[int(cid)] if 0 <= int(cid) < len(CLASS_NAMES) else f"cls_{cid}"
            dets.append(
                Detection(
                    class_id=int(cid),
                    class_name=cname,
                    conf=float(sc),
                    box_xyxy=(x1, y1, x2, y2),
                    center_uv=(u, v),
                )
            )

        return FrameInferenceResult(
            detections=dets,
            preprocess_ms=(t1 - t0) * 1000.0,
            inference_ms=(t2 - t1) * 1000.0,
            postprocess_ms=(t3 - t2) * 1000.0,
        )
