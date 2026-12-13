"""ROS 2 节点 1：桌面模拟相机发布节点（camera_sim_node）。

以 sensor_msgs/Image 持续发布 `/camera/color/image_raw`，采用 `qos_profile_sensor_data`
（Best Effort）以对齐真实 USB/RGB-D 相机及 Gazebo 相机桥接的 QoS 行为。
"""

from __future__ import annotations

import random

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .path_utils import ensure_project_on_path


class CameraSimNode(Node):
    def __init__(self) -> None:
        super().__init__("camera_sim_node")
        self.declare_parameter("publish_hz", 15.0)
        self.declare_parameter("frame_id", "camera_link")
        self.declare_parameter("project_root", "")

        hz = float(self.get_parameter("publish_hz").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        ensure_project_on_path(str(self.get_parameter("project_root").value))

        from src.generate_desktop_dataset import _draw_object, _make_table_background

        self._draw_object = _draw_object
        self._base_bg = _make_table_background(random.Random(7), np.random.default_rng(7), 640, 480)
        self.frame_idx = 0

        self.pub = self.create_publisher(Image, "/camera/color/image_raw", qos_profile_sensor_data)
        self.timer = self.create_timer(1.0 / max(hz, 1.0), self._on_timer)
        self.get_logger().info(f"📷 模拟相机节点已启动：{hz:.1f} Hz -> /camera/color/image_raw (BestEffort QoS)")

    def _on_timer(self) -> None:
        idx = self.frame_idx
        frame_bgr = self._base_bg.copy()
        dx = int(80 * np.sin(idx * 0.06))
        dy = int(45 * np.cos(idx * 0.05))
        self._draw_object(frame_bgr, 0, 200 + dx, 180 + dy, 58, (idx * 2.0) % 180, random.Random(10))
        self._draw_object(frame_bgr, 1, 440 - dx, 240 + dy // 2, 56, 0.0, random.Random(20))
        self._draw_object(frame_bgr, 2, 320 + dx // 2, 350 - dy // 2, 54, (idx * 1.5) % 180, random.Random(30))
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.height, msg.width = frame_bgr.shape[:2]
        msg.encoding = "bgr8"
        msg.step = msg.width * 3
        msg.data = frame_bgr.tobytes()

        self.pub.publish(msg)
        self.frame_idx += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
