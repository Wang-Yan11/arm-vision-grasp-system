"""桌面六轴机械臂抓取目标数据集生成器（Stage 2 积木 1）。

作用（大白话）：
在还没有去老师实验室拍真机照片前，先用程序按真实 YOLO 标注格式生成一套
“俯拍实验桌 4 类抓取工件”数据集（160 张训练 + 40 张验证），自带：
- 真实感桌面纹理、阴影、随机光照与轻微噪声（复习 Sim2Real 域随机化！）
- 少量“逆光过曝 / 昏暗 / 边缘遮挡”困难样本（专门用来抓出真实失败样例做分析！）

以后去实验室拿到真机相机后，直接把实拍图按同样目录结构放进 data/desktop_objects/，
下面的训练与导出脚本一行都不用改！
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

CLASS_NAMES = ["red_block", "blue_cylinder", "green_bolt_box", "yellow_cap"]


def _make_table_background(rng: random.Random, np_rng: np.random.Generator, w: int, h: int, hard_mode: str = "normal") -> np.ndarray:
    """生成带细微纹理和光照渐变的实验桌背景（BGR 格式）。"""
    # 模拟浅灰/木纹/深灰三种实验桌底色
    palette = [
        (215, 222, 228),  # 浅灰实验台
        (175, 198, 218),  # 浅木色桌面
        (150, 158, 165),  # 工业铝型材工作台
    ]
    base_b, base_g, base_r = rng.choice(palette)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = base_b
    bg[:, :, 1] = base_g
    bg[:, :, 2] = base_r

    # 加入微妙的木纹/台面孔阵与光照斜坡
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = ((xx / w - 0.5) * rng.uniform(-25, 25)) + ((yy / h - 0.5) * rng.uniform(-25, 25))
    bg += grad[:, :, None]

    # 模拟光学实验面包板微孔阵（贴近老师图里的黑/灰打孔底座！）
    if rng.random() < 0.45:
        for y in range(24, h, 36):
            for x in range(24, w, 36):
                cv2.circle(bg, (x, y), 2, (base_b - 28, base_g - 28, base_r - 28), -1)

    # 高斯微噪点
    bg += np_rng.normal(0, 4.0, bg.shape).astype(np.float32)

    # 模拟现场困难光照（过曝逆光 / 昏暗车间）
    if hard_mode == "glare":
        cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        spot = np.clip(1.0 - dist / (w * 0.45), 0.0, 1.0) ** 2 * 135.0
        bg += spot[:, :, None]
    elif hard_mode == "dim":
        bg *= 0.42

    return np.clip(bg, 0, 255).astype(np.uint8)


def _draw_object(
    img: np.ndarray,
    cls_id: int,
    cx: int,
    cy: int,
    size: int,
    angle_deg: float,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    """在桌面上画一个带阴影和立体感的工件，并返回真实外接框 (x1, y1, x2, y2)。"""
    h, w = img.shape[:2]
    shadow_offset = (rng.randint(4, 9), rng.randint(4, 9))

    if cls_id == 0:  # red_block（红色铝块，可旋转矩形）
        rw = int(size * rng.uniform(0.95, 1.25))
        rh = int(size * rng.uniform(0.75, 1.05))
        rect = ((cx, cy), (rw, rh), angle_deg)
        box = cv2.boxPoints(rect).astype(np.int32)
        shadow_box = box + np.array(shadow_offset, dtype=np.int32)
        cv2.fillConvexPoly(img, shadow_box, (75, 75, 80))
        color = (rng.randint(30, 58), rng.randint(35, 65), rng.randint(185, 235))
        cv2.fillConvexPoly(img, box, color)
        cv2.polylines(img, [box], True, (25, 25, 130), 2)
        # 中心小高光块
        inner = cv2.boxPoints(((cx, cy), (rw * 0.55, rh * 0.55), angle_deg)).astype(np.int32)
        cv2.polylines(img, [inner], True, (110, 120, 250), 1)
        xs, ys = box[:, 0], box[:, 1]

    elif cls_id == 1:  # blue_cylinder（蓝色金属圆柱，俯视同心圆+反光）
        rad = int(size * 0.52)
        cv2.circle(img, (cx + shadow_offset[0], cy + shadow_offset[1]), rad, (75, 75, 82), -1)
        color = (rng.randint(185, 235), rng.randint(90, 135), rng.randint(25, 55))
        cv2.circle(img, (cx, cy), rad, color, -1)
        cv2.circle(img, (cx, cy), rad, (120, 55, 15), 2)
        cv2.circle(img, (cx - rad // 4, cy - rad // 4), max(3, rad // 3), (245, 185, 110), -1)
        cv2.circle(img, (cx, cy), max(2, rad // 5), (90, 45, 15), -1)
        xs = np.array([cx - rad, cx + rad])
        ys = np.array([cy - rad, cy + rad])

    elif cls_id == 2:  # green_bolt_box（绿色带格零件盒，长条形旋转矩形）
        rw = int(size * rng.uniform(1.35, 1.65))
        rh = int(size * rng.uniform(0.70, 0.90))
        rect = ((cx, cy), (rw, rh), angle_deg)
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(img, box + np.array(shadow_offset, dtype=np.int32), (72, 78, 74))
        color = (rng.randint(45, 80), rng.randint(155, 205), rng.randint(35, 70))
        cv2.fillConvexPoly(img, box, color)
        cv2.polylines(img, [box], True, (25, 100, 25), 2)
        # 画一条中缝线模拟盒盖
        rad_a = math.radians(angle_deg)
        dx, dy = int(math.cos(rad_a) * rw * 0.42), int(math.sin(rad_a) * rw * 0.42)
        cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), (140, 235, 145), 2)
        xs, ys = box[:, 0], box[:, 1]

    else:  # yellow_cap（黄色圆瓶盖，带齿边外环）
        rad = int(size * 0.46)
        cv2.circle(img, (cx + shadow_offset[0], cy + shadow_offset[1]), rad, (78, 78, 75), -1)
        color = (rng.randint(25, 55), rng.randint(195, 235), rng.randint(215, 250))
        cv2.circle(img, (cx, cy), rad, color, -1)
        cv2.circle(img, (cx, cy), int(rad * 0.72), (20, 155, 185), 2)
        cv2.circle(img, (cx, cy), rad, (20, 130, 160), 2)
        xs = np.array([cx - rad, cx + rad])
        ys = np.array([cy - rad, cy + rad])

    x1 = int(np.clip(xs.min(), 0, w - 1))
    y1 = int(np.clip(ys.min(), 0, h - 1))
    x2 = int(np.clip(xs.max(), 0, w - 1))
    y2 = int(np.clip(ys.max(), 0, h - 1))
    return x1, y1, x2, y2


def _boxes_overlap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int], margin: int = 12) -> bool:
    return not (
        b1[2] + margin < b2[0]
        or b1[0] - margin > b2[2]
        or b1[3] + margin < b2[1]
        or b1[1] - margin > b2[3]
    )


def generate_dataset(
    root_dir: str | Path,
    num_train: int = 160,
    num_val: int = 40,
    img_w: int = 640,
    img_h: int = 480,
    seed: int = 42,
) -> Path:
    """生成标准 YOLO 目录结构的桌面抓取数据集，返回 dataset.yaml 路径。"""
    root = Path(root_dir)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    for split, count in [("train", num_train), ("val", num_val)]:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            # 在验证集最后 6 张故意制造极端现场条件（强逆光/昏暗），用来检验模型弱点！
            hard_mode = "normal"
            if split == "val" and idx >= count - 6:
                hard_mode = "glare" if idx % 2 == 0 else "dim"

            img = _make_table_background(rng, np_rng, img_w, img_h, hard_mode=hard_mode)
            placed_boxes: list[tuple[int, int, int, int]] = []
            yolo_lines: list[str] = []

            n_objects = rng.randint(2, 5)
            for _ in range(n_objects):
                cls_id = rng.randint(0, len(CLASS_NAMES) - 1)
                size = rng.randint(46, 78)
                if hard_mode != "normal":
                    size = rng.randint(30, 52)  # 困难样本稍微偏小

                for _attempt in range(25):
                    cx = rng.randint(55, img_w - 55)
                    cy = rng.randint(55, img_h - 55)
                    cand_box = (cx - size, cy - size, cx + size, cy + size)
                    if all(not _boxes_overlap(cand_box, prev) for prev in placed_boxes):
                        angle = rng.uniform(0, 180)
                        x1, y1, x2, y2 = _draw_object(img, cls_id, cx, cy, size, angle, rng)
                        placed_boxes.append((x1, y1, x2, y2))

                        # 转成标准 YOLO 归一化标签：class xc yc w h (全部在 0~1)
                        xc = ((x1 + x2) / 2.0) / img_w
                        yc = ((y1 + y2) / 2.0) / img_h
                        bw = (x2 - x1) / img_w
                        bh = (y2 - y1) / img_h
                        yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                        break

            # 极少部分图轻微模糊，模拟机械臂振动或相机微失焦
            if hard_mode != "normal" or rng.random() < 0.12:
                img = cv2.GaussianBlur(img, (3, 3), 0)

            stem = f"{split}_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

    yaml_path = root / "dataset.yaml"
    yaml_content = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_content, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"✅ 数据集生成完成：{num_train} 张训练图 + {num_val} 张验证图（含 6 张困难逆光/昏暗测试图）")
    print(f"   YOLO 配置文件：{yaml_path}")
    return yaml_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    generate_dataset(project_root / "data" / "desktop_objects")
