"""ROS 2 节点 2：ONNX 视觉检测 + 2D 抓取角估计 + 手眼标定 + TF2 静态广播节点。

功能链路：
1. 以 `qos_profile_sensor_data` 订阅 `/camera/color/image_raw`（兼容 rgb8 与 bgr8 编码）；
2. 调用 ONNX Runtime 推理并估计工件平面抓取偏航角 yaw；
3. 通过 9 点手眼标定矩阵换算到机械臂底座坐标 `base_link`，发布 `/vision/target_pose` 与 `/vision/detection_meta`；
4. 广播静态 TF2 变换 `base_link -> camera_link`。
"""

from __future__ import annotations

import json
import math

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

        self.target_class = str(self.get_parameter("target_class").value)
        conf_th = float(self.get_parameter("conf_threshold").value)
        iou_th = float(self.get_parameter("iou_threshold").value)
        root = ensure_project_on_path(str(self.get_parameter("project_root").value))

        from src.grasp_pose_estimator import estimate_grasp_orientation
        from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
        from src.onnx_detector import OnnxWorkpieceDetector

        self._estimate_orientation = estimate_grasp_orientation
        self.detector = OnnxWorkpieceDetector(root / "weights" / "best.onnx", 640, conf_th, iou_th)
        calib_file = root / "configs" / "hand_eye_calib.yaml"
        self.calibrator = PlanarHandEyeCalibrator.load(calib_file) if calib_file.exists() else build_default_sim_calibration()[0]

        self.tf_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_camera_tf()

        self.pose_pub = self.create_publisher(PointStamped, "/vision/target_pose", 10)
        self.meta_pub = self.create_publisher(String, "/vision/detection_meta", 10)

        self.sub = self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self._on_image,
            qos_profile_sensor_data,
        )
        self.get_logger().info(f"👁️ ONNX 视觉检测节点已启动，追踪目标：{self.target_class}")

    def _publish_static_camera_tf(self) -> None:
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "camera_link"
        t.transform.translation.x = 0.27
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.55
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    def _on_image(self, msg: Image) -> None:
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        frame_bgr = raw[:, :, ::-1].copy() if msg.encoding.lower() == "rgb8" else raw
        res = self.detector.detect(frame_bgr)
        matched = [d for d in res.detections if d.class_name == self.target_class]
        if not matched:
            return

        best = max(matched, key=lambda d: d.conf)
        orient = self._estimate_orientation(frame_bgr, best.box_xyxy)
        x_m, y_m, z_m = self.calibrator.pixel_to_robot(best.center_uv[0], best.center_uv[1])

        pose_msg = PointStamped()
        pose_msg.header.stamp = msg.header.stamp
        pose_msg.header.frame_id = "base_link"
        pose_msg.point.x = x_m
        pose_msg.point.y = y_m
        pose_msg.point.z = z_m
        self.pose_pub.publish(pose_msg)

        meta = {
            "class_name": best.class_name,
            "conf": round(best.conf, 3),
            "infer_ms": round(res.inference_ms, 2),
            "yaw_rad": round(orient.yaw_rad, 4),
            "yaw_deg": round(math.degrees(orient.yaw_rad), 1),
            "pose_m": [round(x_m, 3), round(y_m, 3), round(z_m, 3)],
        }
        self.meta_pub.publish(String(data=json.dumps(meta, ensure_ascii=False)))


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
