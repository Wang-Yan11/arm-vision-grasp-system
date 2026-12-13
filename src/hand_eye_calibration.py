"""Stage 4 积木 1：眼在手外（Eye-to-Hand）桌面手眼标定与坐标换算（对应 REQ-04）。

作用（大白话，机械专业一秒看懂）：
相机看到的是照片里的【像素坐标 (u, v)】（比如第 320 列、第 240 行），
但六轴机械臂听得懂的是【底座物理坐标 (x, y, z)】（单位：米，比如前方 0.28m、左偏 0.05m、高 0.04m）。

怎么做标定（实验室真机也能直接照搬的 9 点平面标定法！）：
1. 在桌面工作区内选 9 个标定角点，用机械臂末端轻触每个点，记录真实物理坐标 (x, y)；
2. 同时用相机拍下这 9 个点的像素坐标 (u, v)；
3. 用 OpenCV findHomography 算出 3x3 变换矩阵 H 并存进 configs/hand_eye_calib.yaml；
4. 算一下“重投影误差（毫米）”，只要平均误差 < 5 mm，标定就通过验收（REQ-04）！
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


class PlanarHandEyeCalibrator:
    """桌面固定俯拍相机的平面手眼标定器（像素 u,v <-> 机械臂底座 x,y,z）。"""

    def __init__(self, homography_matrix: np.ndarray | None = None, default_grasp_z_m: float = 0.04) -> None:
        self.H: np.ndarray | None = homography_matrix
        self.default_grasp_z_m = default_grasp_z_m

    def fit(
        self,
        pixel_points_uv: Sequence[tuple[float, float]],
        robot_points_xy_m: Sequence[tuple[float, float]],
    ) -> dict[str, float]:
        """根据成对的 (u, v) 和 (x, y) 点拟合 3x3 变换矩阵 H，并返回标定误差（毫米）。"""
        src = np.asarray(pixel_points_uv, dtype=np.float64)
        dst = np.asarray(robot_points_xy_m, dtype=np.float64)
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("标定至少需要 4 组成对的像素点与机械臂物理点！")

        H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=0.005)
        if H is None:
            raise RuntimeError("手眼标定矩阵求解失败，请检查标定点是否共线！")
        self.H = H

        # 计算标定重投影误差（单位转成毫米 mm，直观检验精度！）
        errors_mm: list[float] = []
        for (u, v), (true_x, true_y) in zip(src, dst):
            pred_x, pred_y, _ = self.pixel_to_robot(u, v)
            err_m = float(np.hypot(pred_x - true_x, pred_y - true_y))
            errors_mm.append(err_m * 1000.0)

        return {
            "num_points": len(src),
            "mean_error_mm": round(float(np.mean(errors_mm)), 3),
            "max_error_mm": round(float(np.max(errors_mm)), 3),
        }

    def pixel_to_robot(self, u: float, v: float, grasp_z_m: float | None = None) -> tuple[float, float, float]:
        """核心换算函数：把相机像素 (u, v) 变成机械臂底座坐标 (x, y, z)（单位：米）。"""
        if self.H is None:
            raise RuntimeError("尚未完成标定或加载标定文件，self.H 为空！")
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.H)[0, 0]
        z = self.default_grasp_z_m if grasp_z_m is None else float(grasp_z_m)
        return float(mapped[0]), float(mapped[1]), z

    def robot_to_pixel(self, x_m: float, y_m: float) -> tuple[float, float]:
        """逆向换算：把机械臂底座平面坐标 (x, y) 投影回相机像素 (u, v)（用于可视化与仿真对齐）。"""
        if self.H is None:
            raise RuntimeError("尚未完成标定或加载标定文件，self.H 为空！")
        H_inv = np.linalg.inv(self.H)
        pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, H_inv)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def save(self, yaml_path: str | Path, metrics: dict[str, float]) -> None:
        if self.H is None:
            raise RuntimeError("没有可保存的标定矩阵 H！")
        path = Path(yaml_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "calib_version": "1.0.0",
            "mode": "eye_to_hand_planar_homography",
            "unit": "meters",
            "default_grasp_z_m": self.default_grasp_z_m,
            "reprojection_metrics": metrics,
            "homography_3x3": self.H.tolist(),
        }
        path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")

    @classmethod
    def load(cls, yaml_path: str | Path) -> "PlanarHandEyeCalibrator":
        data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        H = np.asarray(data["homography_3x3"], dtype=np.float64)
        return cls(homography_matrix=H, default_grasp_z_m=float(data.get("default_grasp_z_m", 0.04)))


def build_default_sim_calibration(save_path: str | Path | None = None) -> tuple[PlanarHandEyeCalibrator, dict[str, float]]:
    """生成 V1.0 模拟实验桌的 9 点标定数据（带真实亚像素测量微噪），拟合并保存标定文件。

    映射物理直觉（640x480 俯拍画面 -> 机械臂前方桌面工作区）：
    - 画面横向 u (80..560 px) -> 机械臂左右 y (-0.18..+0.18 m)
    - 画面纵向 v (80..400 px) -> 机械臂前后 x (+0.38..+0.16 m，画面越靠上离底座越远)
    """
    rng = np.random.default_rng(42)
    uv_pts: list[tuple[float, float]] = []
    xy_pts: list[tuple[float, float]] = []

    for u in (100.0, 320.0, 540.0):
        for v in (100.0, 240.0, 380.0):
            # 真实桌面物理位置（米）
            x_m = 0.15 + (420.0 - v) / 360.0 * 0.24
            y_m = (u - 320.0) / 520.0 * 0.36
            # 模拟真实相机采角点时存在 ±1.2 像素的微小测量抖动
            u_noisy = u + float(rng.normal(0.0, 1.2))
            v_noisy = v + float(rng.normal(0.0, 1.2))
            uv_pts.append((u_noisy, v_noisy))
            xy_pts.append((x_m, y_m))

    calibrator = PlanarHandEyeCalibrator(default_grasp_z_m=0.04)
    metrics = calibrator.fit(uv_pts, xy_pts)

    target_path = Path(save_path) if save_path else (ROOT / "configs" / "hand_eye_calib.yaml")
    calibrator.save(target_path, metrics)
    return calibrator, metrics


if __name__ == "__main__":
    calib, stats = build_default_sim_calibration()
    print("✅ 手眼标定完成并已保存 configs/hand_eye_calib.yaml！")
    print(f"   标定点数={stats['num_points']} | 平均误差={stats['mean_error_mm']} mm | 最大误差={stats['max_error_mm']} mm（红线 < 5.0 mm）")
    # 顺手验证画面正中心 (320, 240) 对应机械臂底座哪个坐标：
    cx, cy, cz = calib.pixel_to_robot(320, 240)
    print(f"   画面中心像素 (320, 240) -> 机械臂底座坐标: x={cx:.3f}m, y={cy:.3f}m, z={cz:.3f}m")
