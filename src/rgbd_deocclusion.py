"""V2.1 RGB-D 三维高度图重建、未知遮挡几何体分割与自动解堆叠（De-occlusion / Unstacking）感知模块。

解决两大复杂抓取痛点：
1. 局部压盖 / 半遮挡（Partial Occlusion）：
   - 随机未知几何体半压在目标物体上方或紧贴堵死夹爪下指空间；
   - 通过深度图检测目标框内/邻域是否存在高于目标已知单层高度的高层像素块，或双指插指间隙是否被邻近实体阻塞；
   - 采用「顶层深度切片 (h >= h_peak - slice_band)」精准剥离底层目标粘连，提取上层遮挡几何体自身的 3D 坐标、
     短边抓取偏航角 yaw 与高层安全下爪高度 grasp_z（只夹上层几何体，绝不压撞底层目标）。
2. 完全压盖 / 100% 遮挡（Complete Occlusion）：
   - 随机未知几何体把目标严严实实盖在底下，RGB YOLO 完全检不出目标；
   - 在桌面高度图中自动挖除已识别且高度正常的单层非目标物体，并排除远端清障暂存区，
     按 3D 顶面高度从高到低锁定未知压盖物（优先掀开双层堆叠高点），供行为树移走遮挡物直至露出目标！
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

# 与 desktop_arm_6dof.urdf.xacro 中 camera_joint 严格 1:1 对齐的俯拍相机外参与内参
CAMERA_X_M: float = 0.270
CAMERA_Y_M: float = 0.000
CAMERA_Z_M: float = 0.580
CAMERA_HFOV_RAD: float = 1.04719755  # 60 deg

# 已知工件单层平放时的标准高度 (m)，用于识别其上方是否叠加了遮挡几何体
KNOWN_SINGLE_HEIGHT_M: dict[str, float] = {
    "tea_pack": 0.024,
    "earbud_case": 0.026,
    "spray_bottle": 0.064,
    "remote_control": 0.024,
    "red_block": 0.044,
    "blue_cylinder": 0.048,
    "green_bolt_box": 0.036,
    "yellow_cap": 0.032,
}

# 桌面实体有效高度窗：滤除 <14mm 的桌面底噪，以及 >165mm 的高处机械臂连杆/夹爪投影
MIN_ENTITY_HEIGHT_M: float = 0.014
MAX_ENTITY_HEIGHT_M: float = 0.165
STACK_ELEVATION_MARGIN_M: float = 0.011   # 超出单层高度 11mm 以上且具备一定面积即判定存在上层压盖物
TOP_SLICE_BAND_M: float = 0.016           # 顶层深度切片厚度 16mm，将上层遮挡物与底层目标干净剥离
MIN_GRASP_Z_M: float = 0.022
MAX_GRASPABLE_MINOR_MM: float = 76.0      # 双指最大张开内距 80mm，短边 <=76mm 均可稳固夹取


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int = 640
    height: int = 480
    hfov_rad: float = CAMERA_HFOV_RAD
    cam_x_m: float = CAMERA_X_M
    cam_y_m: float = CAMERA_Y_M
    cam_z_m: float = CAMERA_Z_M

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    def pixel_depth_to_robot_xy(self, u: float, v: float, depth_m: float) -> tuple[float, float]:
        """利用真实深度值执行零透视视差的 3D 反投影 (u, v, depth) -> base_link (x_m, y_m)。"""
        f = self.focal_px
        x_m = self.cam_x_m - ((float(v) - self.cy) * float(depth_m)) / f
        y_m = self.cam_y_m - ((float(u) - self.cx) * float(depth_m)) / f
        return float(x_m), float(y_m)


def build_height_map_m(depth_m: np.ndarray, intr: CameraIntrinsics | None = None) -> np.ndarray:
    """将俯拍平面深度图 (32FC1, 单位: m) 转换为桌面以上物理高度图 h(u, v) (单位: m)。"""
    cam = intr or CameraIntrinsics(width=depth_m.shape[1], height=depth_m.shape[0])
    valid = np.isfinite(depth_m) & (depth_m > 0.08) & (depth_m < 1.50)
    h_map = np.where(valid, cam.cam_z_m - depth_m.astype(np.float32), 0.0)
    return np.clip(h_map, 0.0, 0.50).astype(np.float32)


def _extract_obb_from_mask(
    binary_mask: np.ndarray,
    height_map: np.ndarray,
    intr: CameraIntrinsics,
    offset_uv: tuple[int, int] = (0, 0),
) -> dict[str, Any] | None:
    """从二值掩膜提取顶层旋转外接矩形 (OBB)、零视差 3D 坐标、机器人系抓取角 yaw 与分层安全抓取高度。"""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(largest))
    if area_px < 45.0:
        return None

    rect = cv2.minAreaRect(largest)
    (rcx, rcy), (rw, rh), angle_deg = rect
    if rw < rh:
        major_px, minor_px = float(rh), float(rw)
        major_deg = float(angle_deg + 90.0)
    else:
        major_px, minor_px = float(rw), float(rh)
        major_deg = float(angle_deg)

    major_deg = ((major_deg + 90.0) % 180.0) - 90.0
    grasp_img_deg = ((major_deg + 180.0) % 180.0) - 90.0
    img_yaw_rad = math.radians(grasp_img_deg)
    # 俯拍图像顺时针偏航与机器人 base_link Z 轴逆时针偏航互为相反数
    robot_yaw_rad = -img_yaw_rad

    ox, oy = offset_uv
    u_center = float(ox + rcx)
    v_center = float(oy + rcy)

    # 在掩膜内部统计真实顶面高度（取 P90 抗边缘斜坡与单点噪声）
    comp_local = np.zeros_like(binary_mask, dtype=np.uint8)
    cv2.drawContours(comp_local, [largest], -1, 255, thickness=-1)
    h_roi = height_map[oy : oy + binary_mask.shape[0], ox : ox + binary_mask.shape[1]]
    vals = h_roi[comp_local > 0]
    if vals.size == 0:
        return None

    top_z_m = float(np.percentile(vals, 90))
    depth_top_m = max(0.10, intr.cam_z_m - top_z_m)
    x_m, y_m = intr.pixel_depth_to_robot_xy(u_center, v_center, depth_top_m)

    px_to_mm = (depth_top_m / intr.focal_px) * 1000.0
    minor_mm = float(max(1.0, minor_px) * px_to_mm)
    major_mm = float(max(1.0, major_px) * px_to_mm)

    # 高层自适应下爪深度：仅从顶面往下探 15mm，确保抓上层遮挡物时绝不压撞底层被盖目标！
    grasp_z_m = round(max(MIN_GRASP_Z_M, top_z_m - 0.015), 4)
    pts_global = cv2.boxPoints(rect) + np.array([ox, oy], dtype=np.float32)

    return {
        "center_uv": (round(u_center, 1), round(v_center, 1)),
        "pose_m": [round(x_m, 4), round(y_m, 4), grasp_z_m],
        "top_z_m": round(top_z_m, 4),
        "grasp_z_m": grasp_z_m,
        "image_yaw_rad": round(img_yaw_rad, 4),
        "yaw_rad": round(robot_yaw_rad, 4),
        "yaw_deg": round(math.degrees(robot_yaw_rad), 1),
        "minor_width_px": round(max(1.0, minor_px), 1),
        "minor_width_mm": round(minor_mm, 1),
        "major_length_mm": round(major_mm, 1),
        "aspect_ratio": round(major_mm / max(1.0, minor_mm), 2),
        "area_px": round(area_px, 1),
        "obb_points": pts_global.tolist(),
    }


def _check_finger_clearance(
    height_map: np.ndarray,
    center_uv: tuple[float, float],
    img_yaw_rad: float,
    minor_width_px: float,
    clearance_floor_m: float = 0.015,
) -> bool:
    """检查夹爪沿 img_yaw_rad 开合方向在目标两侧指尖落点处是否无邻近物体阻挡。"""
    h_img, w_img = height_map.shape[:2]
    cx, cy = center_uv
    # 指尖中心位于短边外侧约 10 px (~10mm)
    probe_r = 0.5 * minor_width_px + 10.0
    dx = probe_r * math.cos(img_yaw_rad)
    dy = probe_r * math.sin(img_yaw_rad)

    for sign in (-1.0, 1.0):
        px = int(round(cx + sign * dx))
        py = int(round(cy + sign * dy))
        x1, x2 = max(0, px - 3), min(w_img, px + 4)
        y1, y2 = max(0, py - 3), min(h_img, py + 4)
        patch = height_map[y1:y2, x1:x2]
        if patch.size > 0 and float(np.percentile(patch, 85)) > clearance_floor_m:
            return False
    return True


def analyze_rgbd_scene(
    depth_m: np.ndarray,
    rgb_detections: Sequence[Mapping[str, Any]],
    intr: CameraIntrinsics | None = None,
) -> dict[str, Any]:
    """联合分析俯拍 RGB 检测结果与 3D 深度图，输出带真实 3D 定高、遮挡绑定与未知压盖物列表的场景状态。

    参数:
      depth_m: shape (H, W) float32 俯拍深度图（单位：米）
      rgb_detections: 由 YOLO + 2D OBB 初步产出的检测字典列表，每项含 class_name, conf, box_xyxy, center_uv, image_yaw_rad, yaw_rad, pose_m, minor_width_px, aspect_ratio 等
    返回:
      {
        "detections": 增强后的目标列表（含零视差 3D pose_m, top_z_m, grasp_z_m, occluded_by）,
        "occluders": 按清障优先级排序的可抓取遮挡几何体列表
      }
    """
    H, W = depth_m.shape[:2]
    cam = intr or CameraIntrinsics(width=W, height=H)
    height_map = build_height_map_m(depth_m, cam)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # 预先标出那些「已被高置信识别且未发生超高堆叠」的正常已知高个物体（如立放的 64mm 喷雾瓶），避免邻近目标误把喷雾瓶当成压盖物
    unstacked_known_boxes: list[tuple[str, float, int, int, int, int, float]] = []
    known_normal_mask = np.zeros((H, W), dtype=np.uint8)

    for det in rgb_detections:
        cname = str(det["class_name"])
        conf = float(det.get("conf", 0.0))
        bx1, by1, bx2, by2 = [int(round(v)) for v in det["box_xyxy"]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(W, bx2), min(H, by2)
        if bx2 <= bx1 or by2 <= by1:
            continue
        exp_h = KNOWN_SINGLE_HEIGHT_M.get(cname, 0.030)
        roi_h = height_map[by1:by2, bx1:bx2]
        obj_vals = roi_h[(roi_h >= MIN_ENTITY_HEIGHT_M) & (roi_h <= MAX_ENTITY_HEIGHT_M)]
        p92 = float(np.percentile(obj_vals, 92)) if obj_vals.size > 0 else exp_h
        unstacked_known_boxes.append((cname, conf, bx1, by1, bx2, by2, exp_h))

        # 仅挖除高度不超过该已知类别单层上限 (exp_h + 10mm) 的像素；
        # 若该物体上方半压着更高几何体，高层像素 (> exp_h + 10mm) 将完整保留在未知遮挡掩膜中！
        if conf >= 0.30:
            sub_h = height_map[by1:by2, bx1:bx2]
            normal_px = (sub_h <= (exp_h + 0.010)).astype(np.uint8) * 255
            known_normal_mask[by1:by2, bx1:bx2] = np.maximum(known_normal_mask[by1:by2, bx1:bx2], normal_px)

    # 全局像素对应的近似世界 X/Y（用于剔除机械臂底座后方与远端清障暂存区）
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    eff_d = np.where((height_map >= MIN_ENTITY_HEIGHT_M) & (height_map <= MAX_ENTITY_HEIGHT_M), cam.cam_z_m - height_map, 0.555)
    x_map = cam.cam_x_m - ((vv - cam.cy) * eff_d) / cam.focal_px
    y_map = cam.cam_y_m - ((uu - cam.cx) * eff_d) / cam.focal_px

    in_workspace = (x_map >= 0.145) & (x_map <= 0.435) & (np.abs(y_map) <= 0.235)
    # 排除远端左右清障暂存区 (0.385, ±0.185) 避免把刚移走的遮挡块又抓回来
    in_staging_dump = (x_map >= 0.350) & (np.abs(y_map) >= 0.140)

    entity_mask = (
        (height_map >= MIN_ENTITY_HEIGHT_M)
        & (height_map <= MAX_ENTITY_HEIGHT_M)
        & in_workspace
        & (~in_staging_dump)
    ).astype(np.uint8) * 255

    unknown_raw = cv2.bitwise_and(entity_mask, cv2.bitwise_not(known_normal_mask))
    unknown_raw = cv2.morphologyEx(unknown_raw, cv2.MORPH_OPEN, kernel)
    unknown_raw = cv2.morphologyEx(unknown_raw, cv2.MORPH_CLOSE, kernel)

    # 提取所有未知几何体 / 堆叠顶层几何体连通域，并对每个连通域做「顶层深度切片」剥离粘连
    occluders: list[dict[str, Any]] = []
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(unknown_raw, connectivity=8)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 55:
            continue
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        w0 = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h0 = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        comp_crop = (labels[y0 : y0 + h0, x0 : x0 + w0] == lbl)
        h_crop = height_map[y0 : y0 + h0, x0 : x0 + w0]
        comp_heights = h_crop[comp_crop]
        if comp_heights.size == 0:
            continue

        h_peak = float(np.percentile(comp_heights, 96))
        # 顶层深度切片：仅保留距最高顶面 TOP_SLICE_BAND_M (16mm) 以内的顶层表面，彻底切断与底层物体的水平粘连
        slice_floor = max(MIN_ENTITY_HEIGHT_M, h_peak - TOP_SLICE_BAND_M)
        top_slice = (comp_crop & (h_crop >= slice_floor)).astype(np.uint8) * 255
        top_slice = cv2.morphologyEx(top_slice, cv2.MORPH_OPEN, kernel)
        top_slice = cv2.morphologyEx(top_slice, cv2.MORPH_CLOSE, kernel)

        obb_info = _extract_obb_from_mask(top_slice, height_map, cam, offset_uv=(x0, y0))
        if obb_info is None or obb_info["minor_width_mm"] > MAX_GRASPABLE_MINOR_MM:
            continue

        ox_m, oy_m, _ = obb_info["pose_m"]
        is_elevated = bool(obb_info["top_z_m"] >= 0.036)
        in_core_desk = bool(abs(oy_m) <= 0.135 and 0.17 <= ox_m <= 0.40)
        obb_info["id"] = f"occ_{len(occluders)}"
        obb_info["is_elevated_stack"] = is_elevated
        obb_info["in_core_desk"] = in_core_desk
        obb_info["covers_target"] = None
        occluders.append(obb_info)

    # 增强每一个已检出的 RGB 目标：零视差 3D 坐标 + 半压盖检测 + 指尖防碰撞选角
    enhanced_dets: list[dict[str, Any]] = []
    for det in rgb_detections:
        item = dict(det)
        cname = str(item["class_name"])
        exp_h = KNOWN_SINGLE_HEIGHT_M.get(cname, 0.030)
        bx1, by1, bx2, by2 = [int(round(v)) for v in item["box_xyxy"]]
        pad = 12
        px1, py1 = max(0, bx1 - pad), max(0, by1 - pad)
        px2, py2 = min(W, bx2 + pad), min(H, by2 + pad)

        # 检查是否有已提取的顶层 occluder 压在该目标框上方或紧贴侵入目标框
        blocking_occ: dict[str, Any] | None = None
        for occ in occluders:
            ou, ov = occ["center_uv"]
            occ_pts = np.asarray(occ["obb_points"], dtype=np.float32)
            ox1, oy1 = float(occ_pts[:, 0].min()), float(occ_pts[:, 1].min())
            ox2, oy2 = float(occ_pts[:, 0].max()), float(occ_pts[:, 1].max())
            inter_w = max(0.0, min(float(px2), ox2) - max(float(px1), ox1))
            inter_h = max(0.0, min(float(py2), oy2) - max(float(py1), oy1))
            inter_area = inter_w * inter_h

            # 条件 1：高层遮挡物 (top_z > exp_h + 11mm) 与目标框存在实质重叠 -> 半压住目标！
            if occ["top_z_m"] > (exp_h + STACK_ELEVATION_MARGIN_M) and (
                inter_area >= 50.0 or (px1 <= ou <= px2 and py1 <= ov <= py2)
            ):
                if blocking_occ is None or occ["top_z_m"] > blocking_occ["top_z_m"]:
                    blocking_occ = occ

        # 计算目标自身未被压盖部分的真实 3D 高度与坐标
        tbx1, tby1 = max(0, bx1), max(0, by1)
        tbx2, tby2 = min(W, bx2), min(H, by2)
        roi_h = height_map[tby1:tby2, tbx1:tbx2]
        self_vals = roi_h[(roi_h >= MIN_ENTITY_HEIGHT_M) & (roi_h <= exp_h + 0.010)]
        if self_vals.size == 0 and roi_h.size > 0:
            valid_vals = roi_h[(roi_h >= MIN_ENTITY_HEIGHT_M) & (roi_h <= MAX_ENTITY_HEIGHT_M)]
            self_vals = valid_vals

        top_z_m = float(np.percentile(self_vals, 88)) if self_vals.size > 0 else exp_h
        d_self = max(0.10, cam.cam_z_m - top_z_m)
        cu, cv = float(item["center_uv"][0]), float(item["center_uv"][1])
        rx_m, ry_m = cam.pixel_depth_to_robot_xy(cu, cv, d_self)

        if top_z_m <= exp_h + 0.008:
            grasp_z_m = MIN_GRASP_Z_M
        else:
            grasp_z_m = round(max(MIN_GRASP_Z_M, top_z_m - min(exp_h * 0.65, 0.018)), 4)

        # 若未被直接压在顶上，进一步检查双指插指空间是否被旁边紧贴的未知几何体堵死
        img_yaw = float(item.get("image_yaw_rad", -float(item.get("yaw_rad", 0.0))))
        minor_px = float(item.get("minor_width_px", max(16.0, min(bx2 - bx1, by2 - by1) * 0.8)))
        aspect = float(item.get("aspect_ratio", 1.0))

        if blocking_occ is None:
            clear_primary = _check_finger_clearance(height_map, (cu, cv), img_yaw, minor_px)
            if not clear_primary:
                alt_img_yaw = ((math.degrees(img_yaw) + 180.0) % 180.0) - 90.0
                alt_rad = math.radians(alt_img_yaw)
                major_px = minor_px * max(1.0, aspect)
                major_mm = major_px * (d_self / cam.focal_px) * 1000.0
                # 若正交方向宽度 <= 70mm 且两侧指尖无阻挡，自动旋转 90° 避障下爪！
                if major_mm <= 70.0 and _check_finger_clearance(height_map, (cu, cv), alt_rad, major_px):
                    img_yaw = alt_rad
                    item["image_yaw_rad"] = round(img_yaw, 4)
                    item["yaw_rad"] = round(-img_yaw, 4)
                    item["yaw_deg"] = round(math.degrees(-img_yaw), 1)
                else:
                    # 两侧插指空间均被紧贴几何体堵死：寻找距离目标中心最近 (<= 7.5 cm) 的未知几何体先移走！
                    nearest_occ = None
                    nearest_dist = 0.075
                    for occ in occluders:
                        d_xy = math.hypot(occ["pose_m"][0] - rx_m, occ["pose_m"][1] - ry_m)
                        if d_xy < nearest_dist:
                            nearest_dist = d_xy
                            nearest_occ = occ
                    if nearest_occ is not None:
                        blocking_occ = nearest_occ

        if blocking_occ is not None:
            blocking_occ["covers_target"] = cname

        item["pose_m"] = [round(rx_m, 4), round(ry_m, 4), round(grasp_z_m, 4)]
        item["top_z_m"] = round(top_z_m, 4)
        item["grasp_z_m"] = round(grasp_z_m, 4)
        item["occluded_by"] = blocking_occ
        enhanced_dets.append(item)

    # 对全局可疑遮挡物排序：1) 明确压在已知物体上的双层高点优先；2) 核心桌面区优先；3) 顶面越高越优先（从上往下逐层剥洋葱）
    occluders.sort(
        key=lambda o: (
            1 if o.get("covers_target") else 0,
            1 if o.get("is_elevated_stack") else 0,
            1 if o.get("in_core_desk") else 0,
            float(o["top_z_m"]),
            float(o["area_px"]),
        ),
        reverse=True,
    )
    return {"detections": enhanced_dets, "occluders": occluders}
