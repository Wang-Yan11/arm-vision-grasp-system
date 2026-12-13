"""Stage 2 训练与导出模块（V2.0 去重重构版）：
- 复用 src.onnx_detector 中的 letterbox_preprocess 与 decode_onnx_output（彻底消除代码重复）
- 移除所有硬编码本机路径，改用 --base-weights 参数或 weights/yolo26n.pt 默认相对路径
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from src.config_loader import load_and_validate_config
from src.onnx_detector import decode_onnx_output, letterbox_preprocess

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def train_and_export(
    dataset_yaml: str | Path | None = None,
    base_weights: str | Path | None = None,
    epochs: int = 15,
    batch: int = 16,
    skip_train: bool = False,
) -> dict:
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    imgsz = int(cfg["detector"]["input_size_px"])
    conf_thresh = float(cfg["detector"]["conf_threshold"])
    iou_thresh = float(cfg["detector"]["iou_threshold"])

    ds_yaml = Path(dataset_yaml) if dataset_yaml else (ROOT / "data" / "desktop_objects" / "dataset.yaml")
    weights_dir = ROOT / "weights"
    outputs_dir = ROOT / "outputs"
    weights_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    best_pt = weights_dir / "best.pt"
    best_onnx = weights_dir / "best.onnx"
    save_dir = ROOT / "runs" / "stage2_desktop_yolo"

    if not skip_train:
        base_pt = Path(base_weights) if base_weights else (weights_dir / "yolo26n.pt")
        model_source = str(base_pt) if base_pt.exists() else "yolo26n.pt"

        print(f"🚀 [步骤 1/4] 开始在 {'GPU' if torch.cuda.is_available() else 'CPU'} 上微调 YOLO ({epochs} epochs)...")
        model = YOLO(model_source)
        train_res = model.train(
            data=str(ds_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=0 if torch.cuda.is_available() else "cpu",
            workers=0,
            project=str(ROOT / "runs"),
            name="stage2_desktop_yolo",
            exist_ok=True,
            seed=42,
            verbose=False,
        )
        save_dir = Path(train_res.save_dir)
        shutil.copy2(save_dir / "weights" / "best.pt", best_pt)

        print("📦 [步骤 2/4] 导出 ONNX 并执行 onnx.checker 结构安检...")
        exported_path = Path(YOLO(str(best_pt)).export(format="onnx", imgsz=imgsz, opset=17, simplify=False))
        if exported_path.resolve() != best_onnx.resolve():
            shutil.copy2(exported_path, best_onnx)

    onnx.checker.check_model(onnx.load(str(best_onnx)))
    ort_sess = ort.InferenceSession(str(best_onnx), providers=["CPUExecutionProvider"])
    in_meta = ort_sess.get_inputs()[0]
    out_meta = ort_sess.get_outputs()[0]

    val_images = sorted((ds_yaml.parent / "images" / "val").glob("*.jpg"))
    val_labels_dir = ds_yaml.parent / "labels" / "val"

    pt_gpu_model = YOLO(str(best_pt))
    pt_cpu_model = YOLO(str(best_pt))
    warm_img = cv2.imread(str(val_images[0]))
    warm_tensor, _, _, _ = letterbox_preprocess(warm_img, imgsz)
    for _ in range(3):
        if torch.cuda.is_available():
            pt_gpu_model.predict(warm_img, imgsz=imgsz, conf=conf_thresh, device=0, verbose=False)
        pt_cpu_model.predict(warm_img, imgsz=imgsz, conf=conf_thresh, device="cpu", verbose=False)
        ort_sess.run(None, {in_meta.name: warm_tensor})

    lat_pt_gpu, lat_pt_cpu, lat_onnx_cpu = [], [], []
    pixel_errors = []
    worst_samples = []

    for img_path in val_images:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_gpu = pt_gpu_model.predict(img, imgsz=imgsz, conf=conf_thresh, device=0, verbose=False)[0]
            torch.cuda.synchronize()
            lat_pt_gpu.append((time.perf_counter() - t0) * 1000.0)
        else:
            res_gpu = pt_cpu_model.predict(img, imgsz=imgsz, conf=conf_thresh, device="cpu", verbose=False)[0]

        t0 = time.perf_counter()
        _ = pt_cpu_model.predict(img, imgsz=imgsz, conf=conf_thresh, device="cpu", verbose=False)[0]
        lat_pt_cpu.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = letterbox_preprocess(img, imgsz)
        raw_out = ort_sess.run(None, {in_meta.name: tensor})[0]
        onnx_boxes, onnx_scores, onnx_cls = decode_onnx_output(
            raw_out, conf_thresh, iou_thresh, scale, pad_x, pad_y, w, h
        )
        lat_onnx_cpu.append((time.perf_counter() - t0) * 1000.0)

        pt_boxes = res_gpu.boxes.xyxy.cpu().numpy() if len(res_gpu.boxes) else np.empty((0, 4), np.float32)
        if len(pt_boxes) > 0 and len(onnx_boxes) > 0:
            iou_mat = box_iou_matrix(pt_boxes, onnx_boxes)
            for i in range(len(pt_boxes)):
                j = int(iou_mat[i].argmax())
                if iou_mat[i, j] > 0.7:
                    pixel_errors.append(float(np.abs(pt_boxes[i] - onnx_boxes[j]).mean()))

        lbl_path = val_labels_dir / f"{img_path.stem}.txt"
        gt_count = len([ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) if lbl_path.exists() else 0
        pred_count = len(onnx_boxes)
        min_conf = float(onnx_scores.min()) if len(onnx_scores) > 0 else 0.0
        missed = max(0, gt_count - pred_count)
        worst_samples.append((-missed * 10.0 + min_conf, img_path, gt_count, pred_count, onnx_boxes, onnx_scores, onnx_cls))

    worst_samples.sort(key=lambda item: item[0])

    def _stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "fps": round(1000.0 / float(a.mean()), 1),
        }

    mean_px_err = round(float(np.mean(pixel_errors)), 3) if pixel_errors else 0.0
    max_px_err = round(float(np.max(pixel_errors)), 3) if pixel_errors else 0.0

    csv_path = save_dir / "results.csv"
    ep_list, box_loss, map50_list = [], [], []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v.strip() for k, v in row.items()}
                ep_list.append(int(float(row["epoch"])))
                box_loss.append(float(row["train/box_loss"]))
                map50_list.append(float(row["metrics/mAP50(B)"]))

    summary = {
        "req_02_alignment_passed": mean_px_err < 2.0,
        "onnx_input_shape": list(in_meta.shape),
        "onnx_output_shape": list(out_meta.shape),
        "final_mAP50": round(map50_list[-1], 4) if map50_list else 0.0,
        "alignment_error_px": {"mean_px": mean_px_err, "max_px": max_px_err, "matched_boxes": len(pixel_errors)},
        "speed_benchmark": {
            "pytorch_rtx5060_gpu": _stats(lat_pt_gpu) if lat_pt_gpu else {},
            "pytorch_cpu": _stats(lat_pt_cpu),
            "onnxruntime_cpu": _stats(lat_onnx_cpu),
        },
        "hardest_val_samples": [
            {"image": s[1].name, "gt_objects": s[2], "pred_objects": s[3], "min_conf": round(float(s[5].min()) if len(s[5]) else 0.0, 3)}
            for s in worst_samples[:5]
        ],
    }
    (outputs_dir / "stage2_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 微调与 ONNX 导出对齐压测")
    parser.add_argument("--data", type=str, default=None, help="数据集 dataset.yaml 路径")
    parser.add_argument("--base-weights", type=str, default=None, help="预训练权重路径（默认 weights/yolo26n.pt）")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    train_and_export(args.data, args.base_weights, args.epochs, args.batch, args.eval_only)
