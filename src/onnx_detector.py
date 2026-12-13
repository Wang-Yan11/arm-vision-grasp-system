"""Stage 3 积木 1：轻量级、独立可复用的 ONNX 桌面工件检测器（纯 numpy + OpenCV + onnxruntime，零 PyTorch 依赖！）。

架构亮点（大厂部署铁律）：
- 推理部署模块绝不依赖庞大的训练库（torch / ultralytics / matplotlib）！
- 因此在 VMware Ubuntu 24.04（ROS 2 Jazzy）或树莓派/工控机上，只需装极轻量的 onnxruntime 即可秒跑！
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.generate_desktop_dataset import CLASS_NAMES


def letterbox_preprocess(img_bgr: np.ndarray, input_size: int = 640) -> tuple[np.ndarray, float, int, int]:
    """标准 Letterbox 预处理：BGR->RGB -> 等比例缩放+补灰边(114) -> NCHW float32 [0,1]。"""
    h, w = img_bgr.shape[:2]
    scale = min(input_size / w, input_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (input_size - nw) // 2
    pad_y = (input_size - nh) // 2

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), scale, pad_x, pad_y


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """按置信度从高到低执行 NMS，剔除重叠框。"""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while len(order) > 0:
        cur = int(order[0])
        keep.append(cur)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[cur], x1[rest])
        yy1 = np.maximum(y1[cur], y1[rest])
        xx2 = np.minimum(x2[cur], x2[rest])
        yy2 = np.minimum(y2[cur], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[cur] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_thresh]
    return keep


def decode_onnx_output(
    raw_out: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """解码 ONNX 输出、执行按类别 NMS 去重，并还原回原图坐标 (x1, y1, x2, y2)。"""
    arr = np.asarray(raw_out)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.shape[-1] == 6:
        mask = arr[:, 4] >= conf_thresh
        kept = arr[mask]
        if len(kept) == 0:
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64)
        boxes = kept[:, :4].copy()
        scores = kept[:, 4].astype(np.float32)
        cls_ids = kept[:, 5].astype(np.int64)
    else:
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        cls_scores = arr[:, 4:]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(arr)), cls_ids]
        mask = scores >= conf_thresh
        arr, scores, cls_ids = arr[mask], scores[mask], cls_ids[mask]
        if len(arr) == 0:
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64)
        cx, cy, bw, bh = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)

    final_keep: list[int] = []
    for cid in np.unique(cls_ids):
        idxs = np.flatnonzero(cls_ids == cid)
        local_keep = _nms_xyxy(boxes[idxs], scores[idxs], iou_thresh)
        final_keep.extend(idxs[local_keep].tolist())
    final_keep.sort(key=lambda k: float(scores[k]), reverse=True)
    boxes = boxes[final_keep]
    scores = scores[final_keep]
    cls_ids = cls_ids[final_keep]

    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0, orig_w - 1)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0, orig_h - 1)
    return boxes.astype(np.float32), scores, cls_ids


@dataclass(frozen=True)
class Detection:
    """单个被认出来的桌面工件（标准快递盒，方便下游标定和机械臂读取）。"""

    class_id: int
    class_name: str
    conf: float
    box_xyxy: tuple[float, float, float, float]
    center_uv: tuple[float, float]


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
        class_names: list[str] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"找不到 ONNX 权重文件：{self.onnx_path}，请先完成 Stage 2 导出！")

        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.class_names = list(class_names) if class_names is not None else list(CLASS_NAMES)

        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        dummy = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
        for _ in range(2):
            self.session.run(None, {self.input_name: dummy})

    def detect(self, frame_bgr: np.ndarray) -> FrameInferenceResult:
        """输入 OpenCV BGR 图像，输出检测结果列表与 3 段耗时（毫秒）。"""
        h, w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = letterbox_preprocess(frame_bgr, self.input_size)
        t1 = time.perf_counter()

        raw_out = self.session.run(None, {self.input_name: tensor})[0]
        t2 = time.perf_counter()

        boxes, scores, cls_ids = decode_onnx_output(
            raw_out, self.conf_thresh, self.iou_thresh, scale, pad_x, pad_y, w, h
        )
        t3 = time.perf_counter()

        dets: list[Detection] = []
        for box, sc, cid in zip(boxes, scores, cls_ids):
            x1, y1, x2, y2 = map(float, box)
            u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            cname = self.class_names[int(cid)] if 0 <= int(cid) < len(self.class_names) else f"cls_{cid}"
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


class PyTorchWorkpieceDetector:
    """基于 Ultralytics PyTorch 后端的桌面工件检测器（延迟导入 torch/ultralytics，不影响轻量部署）。"""

    def __init__(
        self,
        pt_path: str | Path,
        input_size: int = 640,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.65,
        class_names: list[str] | None = None,
    ) -> None:
        self.pt_path = Path(pt_path)
        if not self.pt_path.exists():
            raise FileNotFoundError(f"找不到 PyTorch 权重文件：{self.pt_path}")
        from ultralytics import YOLO

        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.model = YOLO(str(self.pt_path))
        self.class_names = list(class_names) if class_names is not None else list(CLASS_NAMES)

    def detect(self, frame_bgr: np.ndarray) -> FrameInferenceResult:
        t0 = time.perf_counter()
        res = self.model.predict(
            frame_bgr,
            imgsz=self.input_size,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            verbose=False,
        )[0]
        t1 = time.perf_counter()

        dets: list[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, sc, cid in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = map(float, box)
                u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                cname = self.class_names[int(cid)] if 0 <= int(cid) < len(self.class_names) else f"cls_{cid}"
                dets.append(
                    Detection(
                        class_id=int(cid),
                        class_name=cname,
                        conf=float(sc),
                        box_xyxy=(x1, y1, x2, y2),
                        center_uv=(u, v),
                    )
                )
        t2 = time.perf_counter()
        speed = getattr(res, "speed", {}) or {}
        pre_ms = float(speed.get("preprocess", 0.0))
        inf_ms = float(speed.get("inference", (t1 - t0) * 1000.0))
        post_ms = float(speed.get("postprocess", (t2 - t1) * 1000.0))
        return FrameInferenceResult(detections=dets, preprocess_ms=pre_ms, inference_ms=inf_ms, postprocess_ms=post_ms)


def create_detector_from_config(cfg: dict, project_root: Path) -> OnnxWorkpieceDetector | PyTorchWorkpieceDetector:
    """根据 configs/sim_v1.yaml 的 detector.backend 字段创建对应推理引擎。"""
    det_cfg = cfg["detector"]
    backend = str(det_cfg.get("backend", "onnx")).lower()
    weights_path = project_root / det_cfg["weights_path"]
    input_size = int(det_cfg["input_size_px"])
    conf_th = float(det_cfg["conf_threshold"])
    iou_th = float(det_cfg["iou_threshold"])

    if backend == "onnx":
        return OnnxWorkpieceDetector(weights_path, input_size, conf_th, iou_th)
    if backend == "pytorch":
        pt_weights = weights_path.with_suffix(".pt") if weights_path.suffix == ".onnx" else weights_path
        return PyTorchWorkpieceDetector(pt_weights, input_size, conf_th, iou_th)
    raise ValueError(f"不支持的 detector.backend：{backend!r}（仅支持 'onnx' 或 'pytorch'）")
