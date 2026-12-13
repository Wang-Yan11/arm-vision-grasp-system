"""轻量级本地 YOLO 矩形框标注工具（零额外依赖，仅需 OpenCV，专用于实拍桌面数据集标注）。

使用方式：
  python tools/quick_labeler.py --images data/real_desk/raw_images --out data/real_desk/yolo_dataset

快捷键操作：
  鼠标左键拖拽  : 框选目标物体
  数字键 1 ~ 9  : 切换当前标注类别（默认 1=red_block, 2=blue_cylinder, 3=green_bolt_box, 4=yellow_gear）
  u / Backspace : 撤销最后一个框
  c             : 清空当前图片全部框
  Enter / Space / d : 保存当前图片标签并切换下一张
  a             : 返回上一张图片
  q / Esc       : 保存并自动按 80%/20% 划分 train/val 并生成相对路径 dataset.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_CLASSES = ["red_block", "blue_cylinder", "green_bolt_box", "yellow_cap"]
PALETTE = [
    (40, 45, 225),
    (220, 130, 30),
    (40, 175, 65),
    (20, 195, 235),
    (185, 65, 200),
    (60, 120, 240),
]


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """将像素框 (x1, y1, x2, y2) 转为标准归一化 YOLO 格式 (xc, yc, w, h) ∈ [0, 1]。"""
    lx, rx = sorted((max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))))
    ty, by = sorted((max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))))
    bw = max(0.0, rx - lx)
    bh = max(0.0, by - ty)
    xc = (lx + rx) / 2.0 / max(img_w, 1)
    yc = (ty + by) / 2.0 / max(img_h, 1)
    return (
        round(xc, 6),
        round(yc, 6),
        round(bw / max(img_w, 1), 6),
        round(bh / max(img_h, 1), 6),
    )


def load_yolo_labels(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, int, int, int, int]]:
    """读取已有 YOLO .txt 标签，恢复为 (cls_id, x1, y1, x2, y2) 列表以支持断点续标。"""
    boxes: list[tuple[int, int, int, int, int]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = int(round((xc - bw / 2.0) * img_w))
        y1 = int(round((yc - bh / 2.0) * img_h))
        x2 = int(round((xc + bw / 2.0) * img_w))
        y2 = int(round((yc + bh / 2.0) * img_h))
        boxes.append((cid, x1, y1, x2, y2))
    return boxes


def save_yolo_labels(label_path: Path, boxes: list[tuple[int, int, int, int, int]], img_w: int, img_h: int) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for cid, x1, y1, x2, y2 in boxes:
        xc, yc, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
        if bw > 1e-4 and bh > 1e-4:
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _parse_timestamp_seconds(filename: str) -> int | None:
    import re
    from datetime import datetime

    m = re.search(r"(\d{14})", filename)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
        return int(dt.timestamp())
    except ValueError:
        return None


def export_train_val_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    out_dir: Path,
    classes: list[str],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Path:
    """将已标注图片按场景时间组进行 80%/20% 分组划分（防止相近连拍跨集泄露！），并生成相对路径 dataset.yaml。"""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    labeled_images = [
        p
        for p in sorted(raw_images_dir.iterdir())
        if p.suffix.lower() in exts and (raw_labels_dir / f"{p.stem}.txt").exists()
    ]
    if not labeled_images:
        raise RuntimeError(f"在 {raw_labels_dir} 中未找到已标注标签，请先至少标注 1 张图片！")

    # 若文件名带时间戳，按 6 秒间隔聚成场景组，整组同进 train 或同进 val（防数据泄露）
    ts_list = [_parse_timestamp_seconds(p.name) for p in labeled_images]
    groups: list[list[Path]] = []
    if all(t is not None for t in ts_list) and len(labeled_images) >= 10:
        cur_group: list[Path] = [labeled_images[0]]
        for idx in range(1, len(labeled_images)):
            if abs(ts_list[idx] - ts_list[idx - 1]) <= 6:  # type: ignore[operator]
                cur_group.append(labeled_images[idx])
            else:
                groups.append(cur_group)
                cur_group = [labeled_images[idx]]
        groups.append(cur_group)
    else:
        groups = [[p] for p in labeled_images]

    rng = random.Random(seed)
    rng.shuffle(groups)
    target_val = max(1, int(round(len(labeled_images) * val_ratio))) if len(labeled_images) >= 2 else 0
    max_val_allowed = max(target_val + 2, int(round(len(labeled_images) * (val_ratio + 0.08))))
    val_set: set[Path] = set()
    # 优先选规模适中的场景组，防止单个大组一次性吞掉超过 50% 的样本
    for grp in sorted(groups, key=lambda g: (len(g) > max_val_allowed, rng.random())):
        if len(val_set) >= target_val:
            break
        if len(val_set) + len(grp) <= max_val_allowed and (len(labeled_images) - len(val_set) - len(grp)) >= 1:
            val_set.update(grp)
    # 若分组过粗导致 val 为空，退化为单图均匀补齐
    if not val_set and target_val > 0:
        for p in labeled_images[:: max(1, len(labeled_images) // target_val)][:target_val]:
            val_set.add(p)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for img_path in labeled_images:
        split = "val" if img_path in val_set else "train"
        shutil.copy2(img_path, out_dir / "images" / split / img_path.name)
        shutil.copy2(raw_labels_dir / f"{img_path.stem}.txt", out_dir / "labels" / split / f"{img_path.stem}.txt")

    yaml_path = out_dir / "dataset.yaml"
    # 省略 path 字段时 Ultralytics 会自动以 dataset.yaml 所在目录为根，跨 Windows/Linux 100% 可移植
    payload = {
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def run_interactive_labeler(images_dir: Path, out_dir: Path, classes: list[str], max_display_width: int = 1100) -> None:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in exts]
    if not images:
        raise FileNotFoundError(f"目录中找不到图片文件：{images_dir}")

    raw_labels_dir = images_dir.parent / "raw_labels"
    raw_labels_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    current_cls = 0
    drawing = False
    start_pt = (0, 0)
    cur_pt = (0, 0)
    boxes: list[tuple[int, int, int, int, int]] = []
    scale = 1.0
    img_w, img_h = 1, 1

    win_name = "Quick YOLO Labeler (Drag=Box | 1-4=Class | u=Undo | Enter/d=Next | a=Prev | q=Export)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal drawing, start_pt, cur_pt
        ox, oy = int(round(x / scale)), int(round(y / scale))
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (ox, oy)
            cur_pt = (ox, oy)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            cur_pt = (ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            cur_pt = (ox, oy)
            x1, x2 = sorted((start_pt[0], cur_pt[0]))
            y1, y2 = sorted((start_pt[1], cur_pt[1]))
            if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                boxes.append((current_cls, x1, y1, x2, y2))
        elif event == cv2.EVENT_RBUTTONDOWN:
            # 右键点击任意已有框内部即可精准删除该框（审核 AI 预标注时超级顺手！）
            for b_idx in range(len(boxes) - 1, -1, -1):
                _, bx1, by1, bx2, by2 = boxes[b_idx]
                if bx1 <= ox <= bx2 and by1 <= oy <= by2:
                    boxes.pop(b_idx)
                    break

    cv2.setMouseCallback(win_name, _on_mouse)

    while 0 <= idx < len(images):
        img_path = images[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            idx += 1
            continue
        img_h, img_w = img.shape[:2]
        scale = min(1.0, max_display_width / float(img_w))
        label_path = raw_labels_dir / f"{img_path.stem}.txt"
        boxes = load_yolo_labels(label_path, img_w, img_h)

        while True:
            disp = cv2.resize(img, (int(round(img_w * scale)), int(round(img_h * scale)))) if scale < 1.0 else img.copy()
            for cid, x1, y1, x2, y2 in boxes:
                col = PALETTE[cid % len(PALETTE)]
                p1 = (int(round(x1 * scale)), int(round(y1 * scale)))
                p2 = (int(round(x2 * scale)), int(round(y2 * scale)))
                cv2.rectangle(disp, p1, p2, col, 2)
                cname = classes[cid] if cid < len(classes) else f"cls_{cid}"
                cv2.putText(disp, cname, (p1[0], max(18, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            if drawing:
                col = PALETTE[current_cls % len(PALETTE)]
                p1 = (int(round(start_pt[0] * scale)), int(round(start_pt[1] * scale)))
                p2 = (int(round(cur_pt[0] * scale)), int(round(cur_pt[1] * scale)))
                cv2.rectangle(disp, p1, p2, col, 2)

            hud = f"[{idx + 1}/{len(images)}] {img_path.name} | Active [{current_cls + 1}]: {classes[current_cls]} | Boxes: {len(boxes)}"
            legend = "Keys: " + "  ".join(f"[{i + 1}]{c}" for i, c in enumerate(classes)) + "  |  R-Click=DelBox  Space=Next  q=Finish"
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 56), (15, 23, 42), -1)
            cv2.putText(disp, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (56, 189, 248), 2, cv2.LINE_AA)
            cv2.putText(disp, legend, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv2.LINE_AA)
            cv2.imshow(win_name, disp)

            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            if ord("1") <= key <= ord("9"):
                cand = key - ord("1")
                if cand < len(classes):
                    current_cls = cand
            elif key in (ord("u"), 8):
                if boxes:
                    boxes.pop()
            elif key == ord("c"):
                boxes.clear()
            elif key in (13, 32, ord("d")):
                save_yolo_labels(label_path, boxes, img_w, img_h)
                idx += 1
                break
            elif key == ord("a"):
                save_yolo_labels(label_path, boxes, img_w, img_h)
                idx = max(0, idx - 1)
                break
            elif key in (ord("q"), 27):
                save_yolo_labels(label_path, boxes, img_w, img_h)
                idx = len(images)
                break

    cv2.destroyAllWindows()
    yaml_path = export_train_val_dataset(images_dir, raw_labels_dir, out_dir, classes)
    print(f"✅ 标注完成并已导出标准 YOLO 数据集：{yaml_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="轻量级实拍桌面数据 YOLO 标注工具")
    parser.add_argument("--images", type=str, required=True, help="原始实拍照片目录")
    parser.add_argument("--out", type=str, required=True, help="导出的标准 YOLO 数据集目录")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES, help="类别名称列表")
    args = parser.parse_args()
    run_interactive_labeler(Path(args.images), Path(args.out), list(args.classes))


if __name__ == "__main__":
    main()
