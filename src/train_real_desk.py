"""V2.0 真实实拍桌面数据集（茶包/耳机盒/透明喷雾瓶/遥控器）微调、ONNX 对齐压测与逐类误差分析模块。

特点：
1. 复用 src/onnx_detector.py 与 src/grasp_pose_estimator.py，无重复代码；
2. 独立产出 `weights/real_desk_best.pt` 与 `weights/real_desk_best.onnx`，不覆盖仿真权重；
3. 导出完整逐类 Precision / Recall / mAP@50 / mAP@50-95、PyTorch vs ONNX 精度对齐误差、
   CPU ONNX 推理延迟基准，以及真实验证集（含遮挡/阴影/杂物）检测与 OBB 抓取角可视化报告。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from ultralytics import YOLO

from src.grasp_pose_estimator import estimate_grasp_orientation
from src.onnx_detector import decode_onnx_output, letterbox_preprocess
from src.train_and_export import box_iou_matrix

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent


def train_and_evaluate_real_desk(
    dataset_yaml: Path = ROOT / "data" / "real_desk" / "yolo_dataset" / "dataset.yaml",
    epochs: int = 100,
    batch: int = 8,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.60,
    skip_train: bool = False,
) -> dict:
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"找不到真实桌面数据集配置：{dataset_yaml}")
    ds_meta = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    names_map: dict[int, str] = {int(k): str(v) for k, v in ds_meta["names"].items()}
    class_names = [names_map[i] for i in sorted(names_map.keys())]

    weights_dir = ROOT / "weights"
    outputs_dir = ROOT / "outputs"
    weights_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    best_pt = weights_dir / "real_desk_best.pt"
    best_onnx = weights_dir / "real_desk_best.onnx"
    run_dir = ROOT / "runs" / "v2_real_desk_yolo"

    if not skip_train:
        base_pt = weights_dir / "yolo26n.pt"
        model_src = str(base_pt) if base_pt.exists() else "yolo26n.pt"
        device = 0 if torch.cuda.is_available() else "cpu"
        print(f"🚀 [1/4] 启动 V2.0 真实桌面数据集训练（device={device}, epochs={epochs}, batch={batch}）...")
        model = YOLO(model_src)
        res = model.train(
            data=str(dataset_yaml),
            epochs=epochs,
            imgsz=640,
            batch=batch,
            optimizer="AdamW",
            lr0=0.0025,
            degrees=18.0,
            fliplr=0.5,
            flipud=0.5,
            hsv_h=0.015,
            hsv_s=0.6,
            hsv_v=0.45,
            device=device,
            workers=0,
            project=str(ROOT / "runs"),
            name="v2_real_desk_yolo",
            exist_ok=True,
            seed=42,
            verbose=False,
        )
        run_dir = Path(res.save_dir)
        shutil.copy2(run_dir / "weights" / "best.pt", best_pt)

        print("📦 [2/4] 导出实拍模型 ONNX 并执行结构安检...")
        exported = Path(YOLO(str(best_pt)).export(format="onnx", imgsz=640, opset=17, simplify=False))
        if exported.resolve() != best_onnx.resolve():
            shutil.copy2(exported, best_onnx)

    # 3. 验证集逐类官方指标评估（Ultralytics val）
    print("📊 [3/4] 在严格分组隔离验证集上评估逐类 Precision / Recall / mAP...")
    pt_model = YOLO(str(best_pt))
    val_metrics = pt_model.val(data=str(dataset_yaml), imgsz=640, batch=8, workers=0, verbose=False)

    per_class: dict[str, dict[str, float]] = {}
    for idx, cname in enumerate(class_names):
        p_i, r_i, ap50_i, ap_i = val_metrics.box.class_result(idx)
        per_class[cname] = {
            "precision": round(float(p_i), 4),
            "recall": round(float(r_i), 4),
            "mAP50": round(float(ap50_i), 4),
            "mAP50_95": round(float(ap_i), 4),
        }

    # 4. ONNX 精度对齐 + CPU 延迟压测 + 最难样本定位
    print("⚡ [4/4] 执行 PyTorch vs ONNX 精度对齐检验与 CPU 推理基准压测...")
    onnx.checker.check_model(onnx.load(str(best_onnx)))
    ort_sess = ort.InferenceSession(str(best_onnx), providers=["CPUExecutionProvider"])
    in_name = ort_sess.get_inputs()[0].name

    val_imgs = sorted((dataset_yaml.parent / "images" / "val").glob("*"))
    val_lbls = dataset_yaml.parent / "labels" / "val"

    warm = cv2.imread(str(val_imgs[0]))
    warm_t, _, _, _ = letterbox_preprocess(warm, 640)
    for _ in range(3):
        pt_model.predict(warm, imgsz=(640, 640), rect=False, conf=conf_thresh, iou=iou_thresh, device=0 if torch.cuda.is_available() else "cpu", verbose=False)
        ort_sess.run(None, {in_name: warm_t})

    onnx_lat_ms: list[float] = []
    px_errs: list[float] = []
    vis_records: list[tuple[float, Path, int, int, np.ndarray, np.ndarray, np.ndarray]] = []

    for img_path in val_imgs:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        # 必须显式传 rect=False 保持与 ONNX 固定 [1, 3, 640, 640] 完全一致的正方形 Letterbox 输入！
        pt_res = pt_model.predict(img, imgsz=(640, 640), rect=False, conf=conf_thresh, iou=iou_thresh, device=0 if torch.cuda.is_available() else "cpu", verbose=False)[0]
        pt_boxes = pt_res.boxes.xyxy.cpu().numpy() if len(pt_res.boxes) else np.empty((0, 4), np.float32)

        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = letterbox_preprocess(img, 640)
        raw_out = ort_sess.run(None, {in_name: tensor})[0]
        o_boxes, o_scores, o_cls = decode_onnx_output(raw_out, conf_thresh, iou_thresh, scale, pad_x, pad_y, w, h)
        onnx_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        if len(pt_boxes) > 0 and len(o_boxes) > 0:
            iou_m = box_iou_matrix(pt_boxes, o_boxes)
            for i in range(len(pt_boxes)):
                j = int(iou_m[i].argmax())
                if iou_m[i, j] > 0.7:
                    px_errs.append(float(np.abs(pt_boxes[i] - o_boxes[j]).mean()))

        lbl_p = val_lbls / f"{img_path.stem}.txt"
        gt_n = len([ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]) if lbl_p.exists() else 0
        min_c = float(o_scores.min()) if len(o_scores) else 0.0
        missed = abs(gt_n - len(o_boxes))
        vis_records.append((-missed * 10.0 + min_c, img_path, gt_n, len(o_boxes), o_boxes, o_scores, o_cls))

    vis_records.sort(key=lambda x: x[0])

    lat_arr = np.asarray(onnx_lat_ms, dtype=np.float64)
    summary = {
        "dataset": "real_desk_phone_113_group_split",
        "train_images": len(list((dataset_yaml.parent / "images" / "train").glob("*"))),
        "val_images": len(val_imgs),
        "classes": class_names,
        "overall_metrics": {
            "precision": round(float(val_metrics.box.mp), 4),
            "recall": round(float(val_metrics.box.mr), 4),
            "mAP50": round(float(val_metrics.box.map50), 4),
            "mAP50_95": round(float(val_metrics.box.map), 4),
        },
        "per_class_metrics": per_class,
        "onnx_alignment_px": {
            "mean_px": round(float(np.mean(px_errs)), 3) if px_errs else 0.0,
            "max_px": round(float(np.max(px_errs)), 3) if px_errs else 0.0,
            "matched_boxes": len(px_errs),
        },
        "onnx_cpu_speed": {
            "mean_ms": round(float(lat_arr.mean()), 2),
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "fps": round(1000.0 / float(lat_arr.mean()), 1),
        },
        "hardest_val_samples": [
            {
                "image": r[1].name,
                "gt_count": r[2],
                "pred_count": r[3],
                "min_conf": round(float(r[5].min()) if len(r[5]) else 0.0, 3),
            }
            for r in vis_records[:5]
        ],
    }

    out_json = outputs_dir / "v2_real_desk_eval_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    _plot_real_desk_report(summary, run_dir / "results.csv", vis_records, class_names, outputs_dir / "v2_real_desk_report.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _plot_real_desk_report(
    summary: dict,
    results_csv: Path,
    vis_records: list,
    class_names: list[str],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(15.0, 8.8), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    # Top-left (2 cols): Training curve
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor("#FFFFFF")
    if results_csv.exists():
        ep, map50, map95 = [], [], []
        with results_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v.strip() for k, v in row.items()}
                ep.append(int(float(row["epoch"])))
                map50.append(float(row["metrics/mAP50(B)"]))
                map95.append(float(row["metrics/mAP50-95(B)"]))
        ax1.plot(ep, map50, color="#059669", lw=2.3, label=f"Val mAP@50 (最终 {summary['overall_metrics']['mAP50']*100:.1f}%)")
        ax1.plot(ep, map95, color="#2563EB", lw=2.1, label=f"Val mAP@50-95 (最终 {summary['overall_metrics']['mAP50_95']*100:.1f}%)")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("训练轮次 Epoch", fontsize=9.5)
    ax1.set_ylabel("mAP 分数", fontsize=9.5)
    ax1.set_title("① 真实桌面数据集训练收敛曲线（严格场景分组防泄露验证集）", fontsize=11.0, fontweight="bold", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8)

    # Top-right (2 cols): Per-class mAP@50 and mAP@50-95
    ax2 = fig.add_subplot(gs[0, 2:])
    ax2.set_facecolor("#FFFFFF")
    cn_labels = {
        "tea_pack": "茶包\ntea_pack",
        "earbud_case": "耳机盒\nearbud_case",
        "spray_bottle": "透明喷雾瓶\nspray_bottle",
        "remote_control": "遥控器\nremote_control",
    }
    x = np.arange(len(class_names))
    w_bar = 0.34
    v50 = [summary["per_class_metrics"][c]["mAP50"] * 100.0 for c in class_names]
    v95 = [summary["per_class_metrics"][c]["mAP50_95"] * 100.0 for c in class_names]
    b1 = ax2.bar(x - w_bar / 2, v50, width=w_bar, color="#10B981", label="mAP@50 (%)")
    b2 = ax2.bar(x + w_bar / 2, v95, width=w_bar, color="#3B82F6", label="mAP@50-95 (%)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([cn_labels.get(c, c) for c in class_names], fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("检测精度 (%)", fontsize=9.5)
    ax2.set_title("② 逐类真实检测精度对比（含透明瓶与遮挡验证样本）", fontsize=11.0, fontweight="bold", pad=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.6)

    # Bottom row (4 visual panels): 2 hardest + 2 representative multi-object val samples with LIVE ONNX + OBB yaw!
    chosen = vis_records[:2] + vis_records[-2:]
    palette = [(220, 45, 45), (37, 99, 235), (16, 165, 80), (217, 119, 6)]
    for col_idx, rec in enumerate(chosen):
        ax = fig.add_subplot(gs[1, col_idx])
        _, img_p, gt_n, pred_n, boxes, scores, clss = rec
        img_bgr = cv2.imread(str(img_p))
        for box, sc, cid in zip(boxes, scores, clss):
            x1, y1, x2, y2 = map(int, box)
            col_rgb = palette[int(cid) % len(palette)]
            col_bgr = (col_rgb[2], col_rgb[1], col_rgb[0])
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), col_bgr, 3)
            orient = estimate_grasp_orientation(img_bgr, tuple(map(float, box)))
            cx, cy = int(round(orient.center_uv[0])), int(round(orient.center_uv[1]))
            dx, dy = int(round(32 * math.cos(orient.yaw_rad))), int(round(32 * math.sin(orient.yaw_rad)))
            cv2.line(img_bgr, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 220, 255), 4)
            cv2.putText(
                img_bgr,
                f"{class_names[int(cid)]} {sc:.2f}",
                (x1, max(26, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                col_bgr,
                2,
                cv2.LINE_AA,
            )
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        tag = "困难样本" if col_idx < 2 else "高置信样本"
        ax.set_title(f"[{tag}] {img_p.stem[-8:]}\nGT={gt_n} / Pred={pred_n}", fontsize=9.2, fontweight="bold")
        ax.axis("off")

    om = summary["overall_metrics"]
    al = summary["onnx_alignment_px"]
    sp = summary["onnx_cpu_speed"]
    fig.suptitle(
        f"V2.0 真实手机桌面数据集验收报告（113 张实拍 | mAP@50={om['mAP50']*100:.1f}% | mAP@50-95={om['mAP50_95']*100:.1f}% | ONNX 对齐={al['mean_px']} px | CPU {sp['p50_ms']} ms）",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.savefig(out_png, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ 真实桌面验收报告图已保存：{out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="V2.0 真实实拍桌面模型训练、ONNX 导出与误差分析")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    train_and_evaluate_real_desk(epochs=args.epochs, batch=args.batch, skip_train=args.skip_train)


if __name__ == "__main__":
    main()
