"""ROS 2 节点 2：ONNX 视觉检测 + 2D 抓取角估计 + 手眼标定 + 调试画中画发布节点。

功能链路：
1. 以 `qos_profile_sensor_data` 订阅 `/camera/color/image_raw`（兼容 Gazebo rgb8 与 OpenCV bgr8）；
2. 运行 ONNX Runtime 推理并估计全部检测到工件的抓取偏航角 yaw；
3. 通过手眼标定矩阵换算到机械臂底座坐标 `base_link`，同时发布：
   - `/vision/target_pose`      (PointStamped，当前默认追踪目标坐标)
   - `/vision/detection_meta`   (String JSON，当前默认追踪目标元数据)
   - `/vision/all_detections`   (String JSON，桌面上所有被识别出的工件列表，供多目标中文指令随时查询！)
   - `/vision/debug_image`      (sensor_msgs/Image，带实时检测框/OBB/抓取方向线的可视化画面，可在 RViz2 查看)
4. 可选广播静态 TF2（纯 Python 模拟模式开启；Gazebo 模式下由 robot_state_publisher 统一发布）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster

from .path_utils import ensure_project_on_path


class VisionDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("vision_detector_node")
        self.declare_parameter("target_class", "red_block")
        self.declare_parameter("conf_threshold", 0.35)
        self.declare_parameter("iou_threshold", 0.65)
        self.declare_parameter("project_root", "")
        self.declare_parameter("calib_file", "configs/hand_eye_calib.yaml")
        self.declare_parameter("weights_file", "weights/best.onnx")
        self.declare_parameter("class_names", "")
        self.declare_parameter("publish_static_tf", True)

        self.target_class = str(self.get_parameter("target_class").value)
        conf_th = float(self.get_parameter("conf_threshold").value)
        iou_th = float(self.get_parameter("iou_threshold").value)
        root = ensure_project_on_path(str(self.get_parameter("project_root").value))
        calib_rel = str(self.get_parameter("calib_file").value)
        weights_rel = str(self.get_parameter("weights_file").value)
        cls_raw = str(self.get_parameter("class_names").value).strip()
        class_names = [c.strip() for c in cls_raw.split(",") if c.strip()] if cls_raw else None
        pub_tf = bool(self.get_parameter("publish_static_tf").value)

        from src.grasp_pose_estimator import estimate_grasp_orientation
        from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
        from src.onnx_detector import OnnxWorkpieceDetector

        self._estimate_orientation = estimate_grasp_orientation
        weights_path = Path(weights_rel) if Path(weights_rel).is_absolute() else (root / weights_rel)
        self.detector = OnnxWorkpieceDetector(weights_path, 640, conf_th, iou_th, class_names=class_names)

        calib_path = Path(calib_rel) if Path(calib_rel).is_absolute() else (root / calib_rel)
        self.calibrator = PlanarHandEyeCalibrator.load(calib_path) if calib_path.exists() else build_default_sim_calibration()[0]

        if pub_tf:
            self.tf_broadcaster = StaticTransformBroadcaster(self)
            self._publish_static_camera_tf()

        self.pose_pub = self.create_publisher(PointStamped, "/vision/target_pose", 10)
        self.meta_pub = self.create_publisher(String, "/vision/detection_meta", 10)
        self.all_det_pub = self.create_publisher(String, "/vision/all_detections", 10)
        self.debug_img_pub = self.create_publisher(Image, "/vision/debug_image", qos_profile_sensor_data)

        self.sub = self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self._on_image,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            f"👁️ ONNX 视觉检测节点已启动 | 权重={weights_path.name} | 标定={calib_path.name} | 默认目标={self.target_class}"
        )

    def _publish_static_camera_tf(self) -> None:
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "camera_link"
        t.transform.translation.x = 0.27
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.58
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    def _on_image(self, msg: Image) -> None:
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        frame_bgr = raw[:, :, ::-1].copy() if msg.encoding.lower() == "rgb8" else raw.copy()
        res = self.detector.detect(frame_bgr)

        all_items = []
        vis = frame_bgr.copy()
        for det in res.detections:
            orient = self._estimate_orientation(frame_bgr, det.box_xyxy)
            x_m, y_m, z_m = self.calibrator.pixel_to_robot(det.center_uv[0], det.center_uv[1])
            item = {
                "class_name": det.class_name,
                "conf": round(det.conf, 3),
                "infer_ms": round(res.inference_ms, 2),
                "image_yaw_rad": round(orient.yaw_rad, 4),
                # Gazebo 俯拍相机坐标系中图像顺时针偏航与世界系 Z 轴偏航互为相反数
                "yaw_rad": round(-orient.yaw_rad, 4),
                "yaw_deg": round(math.degrees(-orient.yaw_rad), 1),
                "pose_m": [round(x_m, 4), round(y_m, 4), round(z_m, 4)],
            }
            all_items.append(item)

            # 在调试画面上绘制检测框、OBB 旋转框和夹爪抓取方向线
            x1, y1, x2, y2 = map(int, det.box_xyxy)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (16, 200, 80), 2)
            pts = np.round(orient.obb_points).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 215, 255), 2)
            cx, cy = int(round(orient.center_uv[0])), int(round(orient.center_uv[1]))
            dx = int(round(22 * math.cos(orient.yaw_rad)))
            dy = int(round(22 * math.sin(orient.yaw_rad)))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 140, 255), 2)
            cv2.putText(
                vis,
                f"{det.class_name} {det.conf:.2f} ({x_m:.2f},{y_m:+.2f})",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (16, 230, 90),
                1,
                cv2.LINE_AA,
            )

        self.all_det_pub.publish(
            String(
                data=json.dumps(
                    {"infer_ms": round(res.inference_ms, 2), "detections": all_items},
                    ensure_ascii=False,
                )
            )
        )

        # 发布可视化调试图（转回 rgb8 方便 RViz2 直接预览）
        vis_rgb = vis[:, :, ::-1]
        dbg_msg = Image()
        dbg_msg.header = msg.header
        dbg_msg.height, dbg_msg.width = vis_rgb.shape[:2]
        dbg_msg.encoding = "rgb8"
        dbg_msg.step = dbg_msg.width * 3
        dbg_msg.data = vis_rgb.tobytes()
        self.debug_img_pub.publish(dbg_msg)

        matched = [it for it in all_items if it["class_name"] == self.target_class]
        if not matched:
            return
        best = max(matched, key=lambda d: d["conf"])
        x_m, y_m, z_m = best["pose_m"]

        pose_msg = PointStamped()
        pose_msg.header.stamp = msg.header.stamp
        pose_msg.header.frame_id = "base_link"
        pose_msg.point.x = float(x_m)
        pose_msg.point.y = float(y_m)
        pose_msg.point.z = float(z_m)
        self.pose_pub.publish(pose_msg)
        self.meta_pub.publish(String(data=json.dumps(best, ensure_ascii=False)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisionDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
