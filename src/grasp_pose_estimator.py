"""V2.0 核心视觉算法：基于背景色差分割与最小外接矩形的平面抓取偏航角（Yaw）估计器。

工程价值：
- 仅靠 YOLO 轴对齐框 (x1, y1, x2, y2) 只能拿到物体中心点，遇到旋转放置的长条工件（零件盒、马克笔等），
  二指夹爪容易撞到长边抓飞。
- 本模块在检测框 ROI 内计算前景掩膜（以 ROI 边缘像素为桌面背景色估计，适配浅灰/木纹/实拍书桌），
  通过 cv2.minAreaRect 提取物体主轴方向与短边抓夹宽度，输出供机械臂第 6 轴对齐的抓取偏航角 yaw_rad！
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GraspOrientation2D:
    center_uv: tuple[float, float]
    yaw_rad: float                        # 夹爪开合方向角（垂直于物体长边，弧度 [-pi/2, pi/2]）
    major_axis_deg: float                 # 物体长边朝向角度（度）
    minor_width_px: float                 # 夹爪需张开跨越的短边宽度（像素）
    major_length_px: float                # 物体长边长度（像素）
    aspect_ratio: float                   # 长宽比（~1.0 表示方形/圆形，>1.3 表示明显长条形）
    obb_points: np.ndarray                # 旋转外接矩形 4 个顶点坐标 shape (4, 2)，便于实时绘制


def estimate_grasp_orientation(
    frame_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    pad_px: int = 6,
) -> GraspOrientation2D:
    """在 YOLO 检测框 ROI 内估计目标的旋转外接矩形与二指夹爪对齐角 yaw_rad。"""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    rx1 = max(0, int(math.floor(x1)) - pad_px)
    ry1 = max(0, int(math.floor(y1)) - pad_px)
    rx2 = min(w, int(math.ceil(x2)) + pad_px)
    ry2 = min(h, int(math.ceil(y2)) + pad_px)

    fallback_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    fallback_pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
        return GraspOrientation2D(fallback_center, 0.0, 0.0, max(1.0, x2 - x1), max(1.0, y2 - y1), 1.0, fallback_pts)

    # 1. 在 Lab 色彩空间计算每个像素与 ROI 四条边缘（桌面背景）的色差距离
    roi_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_pixels = np.concatenate(
        [roi_lab[0, :, :], roi_lab[-1, :, :], roi_lab[:, 0, :], roi_lab[:, -1, :]], axis=0
    )
    bg_median = np.median(border_pixels, axis=0)
    # 重点强化 a/b 色度通道并结合亮度，有效压制桌面灰阴影干扰
    diff = roi_lab - bg_median[None, None, :]
    dist_map = np.sqrt(0.35 * (diff[:, :, 0] ** 2) + 1.5 * (diff[:, :, 1] ** 2) + 1.5 * (diff[:, :, 2] ** 2))
    dist_u8 = np.clip(dist_map * 2.5, 0, 255).astype(np.uint8)

    # 2. Otsu 自适应阈值 + 形态学去噪提取最大前景轮廓
    _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return GraspOrientation2D(fallback_center, 0.0, 0.0, max(1.0, x2 - x1), max(1.0, y2 - y1), 1.0, fallback_pts)

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 25.0:
        return GraspOrientation2D(fallback_center, 0.0, 0.0, max(1.0, x2 - x1), max(1.0, y2 - y1), 1.0, fallback_pts)

    # 3. 最小面积旋转矩形提取长短边与主轴朝向
    rect = cv2.minAreaRect(largest)
    (rcx, rcy), (rw, rh), angle_deg = rect
    if rw < rh:
        major_len, minor_w = float(rh), float(rw)
        major_deg = float(angle_deg + 90.0)
    else:
        major_len, minor_w = float(rw), float(rh)
        major_deg = float(angle_deg)

    # 规范化主轴角到 [-90°, 90°)，二指夹爪应垂直于长边夹持短边（+90° 后归约到 [-90°, 90°)）
    major_deg = ((major_deg + 90.0) % 180.0) - 90.0
    grasp_deg = ((major_deg + 90.0 + 90.0) % 180.0) - 90.0
    yaw_rad = math.radians(grasp_deg)

    pts_local = cv2.boxPoints(rect)
    pts_global = pts_local + np.array([rx1, ry1], dtype=np.float32)

    return GraspOrientation2D(
        center_uv=(float(rx1 + rcx), float(ry1 + rcy)),
        yaw_rad=float(yaw_rad),
        major_axis_deg=round(major_deg, 1),
        minor_width_px=round(max(1.0, minor_w), 1),
        major_length_px=round(max(1.0, major_len), 1),
        aspect_ratio=round(major_len / max(1.0, minor_w), 2),
        obb_points=pts_global,
    )
