"""ROS 2 节点 2：ONNX 视觉检测 + 手眼标定 + TF2 广播节点（vision_detector_node）。

作用（大白话）：
1. 订阅 `/camera/color/image_raw` 画面（★ 注意 QoS 必须与相机匹配！）；
2. 复用你前面写的 ONNX 检测器 + 9 点手眼标定矩阵，把像素 (u, v) 变成机械臂底座坐标 (x, y, z)；
3. 把目标坐标发到 `/vision/target_pose` (PointStamped，坐标系 frame_id = "base_link")；
4. 顺手广播静态 TF2 坐标变换 `base_link -> camera_link`，在 VMware 里敲 view_frames 就能画出真实坐标树！
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster


def _ensure_project_on_path(param_root: str) -> Path:
    if param_root:
        root = Path(param_root).resolve()
    else:
        cur = Path(__file__).resolve()
        root = next((p for p in cur.parents if (p / "configs" / "sim_v1.yaml").exists()), Path.cwd())
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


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
        root = _ensure_project_on_path(str(self.get_parameter("project_root").value))

        from src.hand_eye_calibration import PlanarHandEyeCalibrator, build_default_sim_calibration
        from src.onnx_detector import OnnxWorkpieceDetector

        self.detector = OnnxWorkpieceDetector(root / "weights" / "best.onnx", 640, conf_th, iou_th)
        calib_file = root / "configs" / "hand_eye_calib.yaml"
        self.calibrator = PlanarHandEyeCalibrator.load(calib_file) if calib_file.exists() else build_default_sim_calibration()[0]

        # 广播静态 TF2：base_link -> camera_link（俯拍相机在底座正前方 0.27m、上方 0.55m）
        self.tf_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_camera_tf()

        self.pose_pub = self.create_publisher(PointStamped, "/vision/target_pose", 10)
        self.meta_pub = self.create_publisher(String, "/vision/detection_meta", 10)

        # ======================================================================
        # 【王同学动手区】：还记得 Stage 0 毕业检票题吗？！
        # 相机节点是用 qos_profile_sensor_data (Best Effort) 发画面的！
        # 现在下面这行故意写错了默认队列深度 10（Reliable），会导致死活收不到画面！
        # 请把下面第 74 行的数字 10 改成 qos_profile_sensor_data 并保存！
        # ======================================================================
        self.sub = self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self._on_image,
            qos_profile_sensor_data
        )
        self.get_logger().info(f"👁️ ONNX 视觉检测节点已启动！追踪目标：{self.target_class}")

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
        frame_bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        res = self.detector.detect(frame_bgr)
        matched = [d for d in res.detections if d.class_name == self.target_class]
        if not matched:
            return

        best = max(matched, key=lambda d: d.conf)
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
