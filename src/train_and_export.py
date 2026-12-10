"""Stage 2 核心模块：RTX 5060 微调 YOLO + 导出 ONNX + 精度/速度对齐压测。

作用（大白话，直接对应需求 REQ-02）：
1. 用本机 RTX 5060 显卡微调桌面 4 类工件目标检测模型 -> 保存 weights/best.pt
2. 把 PyTorch 模型导出成跨平台标准格式 ONNX -> 保存 weights/best.onnx 并做图体检
3. 在 40 张验证图上做真机实测：
   - 精度对齐：检查 PyTorch 与 ONNX 输出框的像素误差（验收红线 < 2.0 px）
   - 速度压测：实测 PyTorch(GPU) vs PyTorch(CPU) vs ONNX Runtime(CPU) 的 P50/P95 延迟
   - 困难/失败样例收集：把置信度最低或漏检的图存成证据，方便工程迭代！
"""

from __future__ import annotations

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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
LOCAL_PRETRAINED = Path(
    r"C:\Users\wyz47\Desktop\gupao\CNN与目标检测\第三节-实例分割与Mask R-CNN&实战：训练多类目标检测模型\chp17\weights\yolo26n.pt"
)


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
    """按置信度从高到低执行 NMS，剔除重叠框（把 10 个叠在一起的框去重成 1 个！）。"""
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
    """解码 ONNX 输出、执行 NMS 重叠框去重，并把框还原到原图坐标 (x1, y1, x2, y2)。"""
    arr = np.asarray(raw_out)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]

    # yolo26n 导出为 end2end 格式 [N, 6] => [x1, y1, x2, y2, score, class_id]
    if arr.shape[-1] == 6:
        mask = arr[:, 4] >= conf_thresh
        kept = arr[mask]
        if len(kept) == 0:
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64)
        boxes = kept[:, :4].copy()
        scores = kept[:, 4].astype(np.float32)
        cls_ids = kept[:, 5].astype(np.int64)
    else:
        # 兼容 YOLO 标准 [4+C, 8400] 裸输出（导出时不含 NMS，必须自己做 NMS！）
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

    # 按类别做 NMS 去重
    final_keep: list[int] = []
    for cid in np.unique(cls_ids):
        idxs = np.flatnonzero(cls_ids == cid)
        local_keep = _nms_xyxy(boxes[idxs], scores[idxs], iou_thresh)
        final_keep.extend(idxs[local_keep].tolist())
    final_keep.sort(key=lambda k: float(scores[k]), reverse=True)
    boxes = boxes[final_keep]
    scores = scores[final_keep]
    cls_ids = cls_ids[final_keep]

    # restore_boxes：减灰边、除缩放比、裁剪到原图范围
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0, orig_w - 1)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0, orig_h - 1)
    return boxes.astype(np.float32), scores, cls_ids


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


def train_and_export(epochs: int = 15, batch: int = 16, skip_train: bool = False) -> dict:
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    imgsz = int(cfg["detector"]["input_size_px"])
    conf_thresh = float(cfg["detector"]["conf_threshold"])
    iou_thresh = float(cfg["detector"]["iou_threshold"])
    dataset_yaml = ROOT / "data" / "desktop_objects" / "dataset.yaml"
    weights_dir = ROOT / "weights"
    outputs_dir = ROOT / "outputs"
    weights_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    best_pt = weights_dir / "best.pt"
    best_onnx = weights_dir / "best.onnx"
    save_dir = ROOT / "runs" / "stage2_desktop_yolo"

    if not skip_train:
        # 1. 准备本地预训练底模（免联网下载）
        base_pt = weights_dir / "yolo26n.pt"
        if not base_pt.exists():
            shutil.copy2(LOCAL_PRETRAINED, base_pt)

        print(f"🚀 [步骤 1/4] 开始在 {'RTX 5060 GPU' if torch.cuda.is_available() else 'CPU'} 上微调 YOLO ({epochs} epochs)...")
        model = YOLO(str(base_pt))
        train_res = model.train(
            data=str(dataset_yaml),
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
        print(f"✅ 微调完成！最佳权重已保存至：{best_pt}")

        # 2. 导出 ONNX 并执行图结构安检
        print("📦 [步骤 2/4] 导出 ONNX 并执行 onnx.checker 结构安检...")
        best_model = YOLO(str(best_pt))
        exported_path = Path(best_model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False))
        if exported_path.resolve() != best_onnx.resolve():
            shutil.copy2(exported_path, best_onnx)
    else:
        print("⏭️ 复用已训好的 best.pt 与 best.onnx，直接跑精度对齐与测速报告...")

    onnx_proto = onnx.load(str(best_onnx))
    onnx.checker.check_model(onnx_proto)
    ort_sess = ort.InferenceSession(str(best_onnx), providers=["CPUExecutionProvider"])
    in_meta = ort_sess.get_inputs()[0]
    out_meta = ort_sess.get_outputs()[0]
    print(f"✅ ONNX 结构安检通过！输入张量: {in_meta.name} {in_meta.shape} | 输出张量: {out_meta.name} {out_meta.shape}")

    # 3. 三引擎速度压测 + PyTorch vs ONNX 框精度对齐验收
    print("⏱️ [步骤 3/4] 在 40 张验证图上执行三引擎测速与 PyTorch/ONNX 精度对齐...")
    val_images = sorted((ROOT / "data" / "desktop_objects" / "images" / "val").glob("*.jpg"))
    val_labels_dir = ROOT / "data" / "desktop_objects" / "labels" / "val"

    pt_gpu_model = YOLO(str(best_pt))
    pt_cpu_model = YOLO(str(best_pt))
    # 预热 3 帧，消除首次 CUDA/CPU 冷启动抖动
    warm_img = cv2.imread(str(val_images[0]))
    warm_tensor, _, _, _ = letterbox_preprocess(warm_img, imgsz)
    for _ in range(3):
        if torch.cuda.is_available():
            pt_gpu_model.predict(warm_img, imgsz=imgsz, conf=conf_thresh, device=0, verbose=False)
        pt_cpu_model.predict(warm_img, imgsz=imgsz, conf=conf_thresh, device="cpu", verbose=False)
        ort_sess.run(None, {in_meta.name: warm_tensor})

    lat_pt_gpu, lat_pt_cpu, lat_onnx_cpu = [], [], []
    pixel_errors = []
    worst_samples = []  # 记录 (min_conf_or_miss_score, img_path, gt_count, pred_count, boxes, scores, cls_ids)

    for img_path in val_images:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # (a) PyTorch GPU
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_gpu = pt_gpu_model.predict(img, imgsz=imgsz, conf=conf_thresh, device=0, verbose=False)[0]
            torch.cuda.synchronize()
            lat_pt_gpu.append((time.perf_counter() - t0) * 1000.0)
        else:
            res_gpu = pt_cpu_model.predict(img, imgsz=imgsz, conf=conf_thresh, device="cpu", verbose=False)[0]

        # (b) PyTorch CPU
        t0 = time.perf_counter()
        _ = pt_cpu_model.predict(img, imgsz=imgsz, conf=conf_thresh, device="cpu", verbose=False)[0]
        lat_pt_cpu.append((time.perf_counter() - t0) * 1000.0)

        # (c) ONNX Runtime CPU（真实部署预处理 + 推理 + NMS + 坐标还原）
        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = letterbox_preprocess(img, imgsz)
        raw_out = ort_sess.run(None, {in_meta.name: tensor})[0]
        onnx_boxes, onnx_scores, onnx_cls = decode_onnx_output(
            raw_out, conf_thresh, iou_thresh, scale, pad_x, pad_y, w, h
        )
        lat_onnx_cpu.append((time.perf_counter() - t0) * 1000.0)

        # 精度对齐：计算同一张图上 PyTorch 与 ONNX 匹配框的像素坐标误差
        pt_boxes = res_gpu.boxes.xyxy.cpu().numpy() if len(res_gpu.boxes) else np.empty((0, 4), np.float32)
        if len(pt_boxes) > 0 and len(onnx_boxes) > 0:
            iou_mat = box_iou_matrix(pt_boxes, onnx_boxes)
            for i in range(len(pt_boxes)):
                j = int(iou_mat[i].argmax())
                if iou_mat[i, j] > 0.7:
                    err = float(np.abs(pt_boxes[i] - onnx_boxes[j]).mean())
                    pixel_errors.append(err)

        # 读取真实标签，统计该图是否漏检或低置信
        lbl_path = val_labels_dir / f"{img_path.stem}.txt"
        gt_lines = [ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gt_count = len(gt_lines)
        pred_count = len(onnx_boxes)
        min_conf = float(onnx_scores.min()) if len(onnx_scores) > 0 else 0.0
        missed = max(0, gt_count - pred_count)
        # 优先排前面：有漏检的图，其次是置信度偏低的困难图
        severity = -missed * 10.0 + min_conf
        worst_samples.append((severity, img_path, gt_count, pred_count, onnx_boxes, onnx_scores, onnx_cls))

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
    req02_passed = mean_px_err < 2.0

    # 读取训练曲线 CSV
    csv_path = save_dir / "results.csv"
    ep_list, box_loss, map50_list = [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v.strip() for k, v in row.items()}
            ep_list.append(int(float(row["epoch"])))
            box_loss.append(float(row["train/box_loss"]))
            map50_list.append(float(row["metrics/mAP50(B)"]))

    summary = {
        "req_02_alignment_passed": req02_passed,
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

    (outputs_dir / "stage2_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. 生成 Stage 2 交付级可视化报告图（训练曲线 + 三引擎延迟对比 + 3张困难/边缘样例）
    print("📊 [步骤 4/4] 生成 Stage 2 验收图表与困难样例图...")
    _plot_stage2_report(ep_list, box_loss, map50_list, summary, worst_samples[:3], outputs_dir / "stage2_report.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _plot_stage2_report(ep_list, box_loss, map50_list, summary, hard3, out_path: Path) -> None:
    fig = plt.figure(figsize=(14.4, 8.6), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.44)

    # Top-Left: Training Box Loss & mAP50
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.set_facecolor("#FFFFFF")
    l1 = ax1.plot(ep_list, [m * 100 for m in map50_list], "-o", color="#059669", lw=2.5, ms=5, label="验证集 mAP@50 (%) ↑")
    ax1.set_xlabel("微调轮数 Epoch（RTX 5060 实训）", fontsize=10.2, color="#334155")
    ax1.set_ylabel("mAP@50 (%)", fontsize=10.2, color="#059669", fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(ep_list, box_loss, "--s", color="#DC2626", lw=2.0, ms=4.5, label="训练集 Box Loss ↓")
    ax1_r.set_ylabel("Box Loss", fontsize=10.2, color="#DC2626", fontweight="bold")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=9.2, frameon=True, facecolor="#F8FAFC")
    ax1.set_title(
        f"① RTX 5060 微调曲线（最终 mAP@50 = {summary['final_mAP50']*100:.1f}% | ONNX 对齐平均误差 = {summary['alignment_error_px']['mean_px']} px）",
        fontsize=11.5, fontweight="bold", color="#0F172A", pad=8,
    )

    # Top-Right: 3-Backend Latency Comparison Bar Chart
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    sb = summary["speed_benchmark"]
    names = ["PyTorch\n(CPU)", "ONNX Runtime\n(CPU·VMware用)", "PyTorch\n(RTX 5060)"]
    p50s = [sb["pytorch_cpu"]["p50_ms"], sb["onnxruntime_cpu"]["p50_ms"], sb["pytorch_rtx5060_gpu"]["p50_ms"]]
    p95s = [sb["pytorch_cpu"]["p95_ms"], sb["onnxruntime_cpu"]["p95_ms"], sb["pytorch_rtx5060_gpu"]["p95_ms"]]
    x = np.arange(len(names))
    w = 0.34
    b1 = ax2.bar(x - w / 2, p50s, w, color="#3B82F6", label="P50 中位延迟(ms)")
    b2 = ax2.bar(x + w / 2, p95s, w, color="#F59E0B", label="P95 长尾延迟(ms)")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=9.0)
    ax2.set_ylabel("单帧耗时 (ms，越低越快)", fontsize=9.8, color="#334155")
    ax2.set_ylim(0, max(p95s) * 1.28)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.4, loc="upper right")
    ax2.set_title("② 三引擎单帧延迟压测（40张验证图）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)

    # Bottom Row: 3 Hardest / Lowest-Confidence Validation Samples (ONNX inference visual check)
    cls_names = ["red_block", "blue_cyl", "green_box", "yellow_cap"]
    colors = [(220, 40, 40), (35, 110, 225), (25, 165, 65), (225, 165, 15)]
    for idx, sample in enumerate(hard3):
        _, img_path, gt_cnt, pred_cnt, boxes, scores, cls_ids = sample
        ax_img = fig.add_subplot(gs[1, idx])
        img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        for box, sc, cid in zip(boxes, scores, cls_ids):
            x1, y1, x2, y2 = map(int, box)
            col = colors[int(cid) % len(colors)]
            cv2.rectangle(img_rgb, (x1, y1), (x2, y2), col, 2)
            label = f"{cls_names[int(cid)]} {sc:.2f}"
            cv2.putText(img_rgb, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
        ax_img.imshow(img_rgb)
        ax_img.axis("off")
        min_c = float(scores.min()) if len(scores) else 0.0
        tag = "[漏检]" if pred_cnt < gt_cnt else f"最低置信={min_c:.2f}"
        ax_img.set_title(
            f"困难/边缘样例 {idx+1}: {img_path.name}\n真值 {gt_cnt} 个 / ONNX检出 {pred_cnt} 个 ({tag})",
            fontsize=9.6, fontweight="bold", color="#DC2626" if pred_cnt < gt_cnt else "#1E293B", pad=6,
        )

    fig.suptitle(
        "Stage 2 实测验收报告：RTX 5060 微调桌面工件 YOLO + ONNX 精度对齐与速度对比（REQ-02）",
        fontsize=14.8, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.subplots_adjust(left=0.06, right=0.94, top=0.90, bottom=0.04)
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Stage 2 验收图表已保存：{out_path}")


if __name__ == "__main__":
    import sys

    skip = "--eval-only" in sys.argv
    train_and_export(epochs=15, batch=16, skip_train=skip)
