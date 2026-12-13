"""V2.0 Human-in-the-Loop 半自动滚雪球预标注引擎（Auto Pre-Labeler）。

工作流（工业界提效 70% 的标准数据闭环）：
1. 读取用户已精标的 ~30 张种子图片与 `data/real_desk/raw_labels/` 标签；
2. 导出临时种子训练集，在本地 RTX 5060 GPU 上快速微调初代 YOLO 模型（约 20~35 秒）；
3. 用初代模型对 `data/real_desk/clean_images/` 中剩余未标注的图片自动推理预打框，
   写入 `data/real_desk/raw_labels/`（绝对不覆盖用户已经手标好的 30 张种子标签！）；
4. 输出预标注统计与低置信度重点复核清单，之后打开 `quick_labeler.py` 一路空格核验纠偏即可！
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from tools.quick_labeler import export_train_val_dataset, save_yolo_labels

ROOT = Path(__file__).resolve().parent.parent
REAL_CLASSES = ["tea_pack", "earbud_case", "spray_bottle", "remote_control"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_seed_train_and_prelabel(
    seed_dir: Path,
    clean_dir: Path,
    raw_labels_dir: Path,
    classes: list[str],
    epochs: int = 45,
    conf_thresh: float = 0.25,
) -> Path:
    seed_imgs = [p for p in sorted(seed_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    labeled_seeds = [p for p in seed_imgs if (raw_labels_dir / f"{p.stem}.txt").exists()]
    if len(labeled_seeds) < 10:
        raise RuntimeError(
            f"在 {raw_labels_dir} 中仅找到 {len(labeled_seeds)} 张已标注种子图（至少需要 10 张，推荐标完 30 张）！"
        )

    print(f"🌱 检测到 {len(labeled_seeds)}/{len(seed_imgs)} 张已精标种子图，正在构建全量 30 张种子预标注训练集...")
    seed_ds_dir = clean_dir.parent / "_seed_yolo_tmp"
    if seed_ds_dir.exists():
        shutil.rmtree(seed_ds_dir)
    # 预标注模型需要吃满全部 30 张人工种子样本（每类全部 14~15 个实例），保证 4 类全覆盖高召回！
    for split in ("train", "val"):
        (seed_ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (seed_ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    for idx_s, img_p in enumerate(labeled_seeds):
        lbl_p = raw_labels_dir / f"{img_p.stem}.txt"
        shutil.copy2(img_p, seed_ds_dir / "images" / "train" / img_p.name)
        shutil.copy2(lbl_p, seed_ds_dir / "labels" / "train" / lbl_p.name)
        if idx_s % 5 == 0:
            shutil.copy2(img_p, seed_ds_dir / "images" / "val" / img_p.name)
            shutil.copy2(lbl_p, seed_ds_dir / "labels" / "val" / lbl_p.name)

    import yaml

    seed_yaml = seed_ds_dir / "dataset.yaml"
    seed_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "names": {i: c for i, c in enumerate(classes)},
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    base_weights = ROOT / "weights" / "yolo26n.pt"
    if not base_weights.exists():
        base_weights = Path("yolo26n.pt")
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"🚀 启动初代种子模型训练（device={device}, epochs={epochs}, imgs={len(labeled_seeds)}, batch=4, 俯拍旋转增强）...")

    model = YOLO(str(base_weights))
    model.train(
        data=str(seed_yaml),
        epochs=epochs,
        imgsz=640,
        batch=4,
        optimizer="AdamW",
        lr0=0.003,
        degrees=18.0,
        fliplr=0.5,
        flipud=0.5,
        device=device,
        project=str(ROOT / "runs"),
        name="real_desk_seed_v1",
        exist_ok=True,
        workers=0,
        verbose=False,
    )

    seed_best = ROOT / "runs" / "real_desk_seed_v1" / "weights" / "best.pt"
    if not seed_best.exists():
        raise FileNotFoundError(f"未找到训练产出的种子权重：{seed_best}")

    print(f"\n🤖 初代种子模型训练完成！开始自动预标注剩余未标注图片（conf >= {conf_thresh}）...")
    infer_model = YOLO(str(seed_best))
    clean_imgs = [p for p in sorted(clean_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]

    skipped_seed = 0
    prelabeled = 0
    cls_counter: Counter[str] = Counter()
    low_conf_review: list[str] = []

    for img_path in clean_imgs:
        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            skipped_seed += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = infer_model.predict(img, imgsz=640, conf=conf_thresh, iou=0.60, verbose=False)[0]

        boxes: list[tuple[int, int, int, int, int]] = []
        min_conf = 1.0
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, sc, cid in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = map(int, box)
                boxes.append((int(cid), x1, y1, x2, y2))
                cname = classes[int(cid)] if 0 <= int(cid) < len(classes) else f"cls_{cid}"
                cls_counter[cname] += 1
                min_conf = min(min_conf, float(sc))

        save_yolo_labels(lbl_path, boxes, w, h)
        prelabeled += 1
        if len(boxes) == 0 or min_conf < 0.55:
            low_conf_review.append(f"{img_path.name} (boxes={len(boxes)}, min_conf={min_conf:.2f})")

    summary = {
        "human_seed_kept": skipped_seed,
        "auto_prelabeled_images": prelabeled,
        "prelabeled_box_counts": dict(cls_counter),
        "needs_careful_review_count": len(low_conf_review),
        "needs_careful_review_samples": low_conf_review[:15],
        "seed_weights": str(seed_best),
    }
    out_json = clean_dir.parent / "prelabel_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n🎉 自动预标注全部完成！")
    print(f"   • 保留你手标的种子图：{skipped_seed} 张（原封不动）")
    print(f"   • AI 自动预标注新图：{prelabeled} 张")
    print(f"   • 自动框出各类数量：{dict(cls_counter)}")
    print(f"   • 建议重点检查（低置信或空框）：{len(low_conf_review)} 张")
    print("\n👉 下一步：运行 quick_labeler.py 审阅全部 113 张（框得准的直接按空格跳过，框歪的右键删掉重画，最后按 q 导出）：")
    print(
        f"   python tools/quick_labeler.py --images data/real_desk/clean_images "
        f"--out data/real_desk/yolo_dataset --classes {' '.join(classes)}"
    )
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-in-the-Loop 半自动种子训练与剩余图片预标注")
    parser.add_argument("--seed-dir", type=str, default=str(ROOT / "data" / "real_desk" / "seed_30"))
    parser.add_argument("--clean-dir", type=str, default=str(ROOT / "data" / "real_desk" / "clean_images"))
    parser.add_argument("--labels-dir", type=str, default=str(ROOT / "data" / "real_desk" / "raw_labels"))
    parser.add_argument("--classes", nargs="+", default=REAL_CLASSES)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    run_seed_train_and_prelabel(
        Path(args.seed_dir),
        Path(args.clean_dir),
        Path(args.labels_dir),
        list(args.classes),
        epochs=args.epochs,
        conf_thresh=args.conf,
    )


if __name__ == "__main__":
    main()
