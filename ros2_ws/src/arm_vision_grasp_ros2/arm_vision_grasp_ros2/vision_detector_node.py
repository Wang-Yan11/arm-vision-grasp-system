"""ROS 2 节点 2：ONNX + RGB-D 3D 视觉感知 + 未知压盖几何体分割 + 2D/3D 抓取角估计节点。

功能链路：
1. 以 `qos_profile_sensor_data` 订阅 `/camera/color/image_raw` 与可选深度流 `/camera/depth/image_raw`（32FC1）；
2. 运行 ONNX Runtime 推理并估计全部检测到工件的抓取偏航角 yaw；
3. 若存在同步深度图，自动激活 `analyze_rgbd_scene`：
   - 执行零透视视差的 3D 反投影 (u, v, depth) -> base_link (x, y, grasp_z)；
   - 通过顶层深度切片定位半压或完全盖住目标的未知随机几何体 (`occluders`)，并支持指尖避障选角；
   - 无深度图时平滑回退至 9 点平面单应性标定。
4. 发布：
   - `/vision/target_pose`      (PointStamped，当前默认追踪目标坐标)
   - `/vision/detection_meta`   (String JSON，当前默认追踪目标元数据)
   - `/vision/all_detections`   (String JSON，含 `detections` 与 `occluders` 完整 3D 场景状态)
   - `/vision/debug_image`      (sensor_msgs/Image，绘制已知目标框 + 未知遮挡几何体洋红 OBB 框)
"""

from __future__ import annotations

import json
import math
import threading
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
        from src.rgbd_deocclusion import analyze_rgbd_scene

        self._estimate_orientation = estimate_grasp_orientation
        self._analyze_rgbd = analyze_rgbd_scene
        weights_path = Path(weights_rel) if Path(weights_rel).is_absolute() else (root / weights_rel)
        self.detector = OnnxWorkpieceDetector(weights_path, 640, conf_th, iou_th, class_names=class_names)

        calib_path = Path(calib_rel) if Path(calib_rel).is_absolute() else (root / calib_rel)
        self.calibrator = PlanarHandEyeCalibrator.load(calib_path) if calib_path.exists() else build_default_sim_calibration()[0]

        self._depth_lock = threading.Lock()
        self._latest_depth_m: np.ndarray | None = None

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
        self.depth_sub = self.create_subscription(
            Image,
            "/camera/depth/image_raw",
            self._on_depth,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            f"👁️ RGB-D ONNX 视觉感知节点已启动 | 权重={weights_path.name} | 标定={calib_path.name} | 默认目标={self.target_class}"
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

    def _on_depth(self, msg: Image) -> None:
        try:
            enc = msg.encoding.lower()
            if "32fc1" in enc:
                arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
            elif "16uc1" in enc:
                arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 0.001
            else:
                return
            with self._depth_lock:
                self._latest_depth_m = arr
        except Exception:
            pass

    def _on_image(self, msg: Image) -> None:
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        frame_bgr = raw[:, :, ::-1].copy() if msg.encoding.lower() == "rgb8" else raw.copy()
        res = self.detector.detect(frame_bgr)

        prelim_items = []
        for det in res.detections:
            orient = self._estimate_orientation(frame_bgr, det.box_xyxy)
            x_m, y_m, z_m = self.calibrator.pixel_to_robot(det.center_uv[0], det.center_uv[1])
            prelim_items.append(
                {
                    "class_name": det.class_name,
                    "conf": round(det.conf, 3),
                    "infer_ms": round(res.inference_ms, 2),
                    "box_xyxy": [round(v, 1) for v in det.box_xyxy],
                    "center_uv": [round(orient.center_uv[0], 1), round(orient.center_uv[1], 1)],
                    "obb_points": orient.obb_points.tolist(),
                    "minor_width_px": orient.minor_width_px,
                    "aspect_ratio": orient.aspect_ratio,
                    "image_yaw_rad": round(orient.yaw_rad, 4),
                    "yaw_rad": round(-orient.yaw_rad, 4),
                    "yaw_deg": round(math.degrees(-orient.yaw_rad), 1),
                    "pose_m": [round(x_m, 4), round(y_m, 4), round(z_m, 4)],
                    "top_z_m": round(z_m, 4),
                    "grasp_z_m": 0.022,
                    "occluded_by": None,
                }
            )

        with self._depth_lock:
            depth_m = self._latest_depth_m.copy() if self._latest_depth_m is not None else None

        occluders = []
        has_depth = depth_m is not None and depth_m.shape[:2] == frame_bgr.shape[:2]
        if has_depth:
            rgbd_scene = self._analyze_rgbd(depth_m, prelim_items)
            all_items = rgbd_scene["detections"]
            occluders = rgbd_scene["occluders"]
        else:
            all_items = prelim_items

        vis = frame_bgr.copy()
        # 1. 绘制已知目标检测框与抓取方向
        for item in all_items:
            x1, y1, x2, y2 = map(int, item["box_xyxy"])
            is_occ = item.get("occluded_by") is not None
            box_col = (0, 140, 255) if is_occ else (16, 200, 80)
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)
            pts = np.round(np.asarray(item["obb_points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 215, 255), 2)
            cx, cy = int(round(item["center_uv"][0])), int(round(item["center_uv"][1]))
            img_yaw = float(item["image_yaw_rad"])
            dx = int(round(22 * math.cos(img_yaw)))
            dy = int(round(22 * math.sin(img_yaw)))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 140, 255), 2)
            px_m, py_m, _ = item["pose_m"]
            occ_tag = " [OCCLUDED]" if is_occ else ""
            cv2.putText(
                vis,
                f"{item['class_name']} {item['conf']:.2f} ({px_m:.2f},{py_m:+.2f}){occ_tag}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                box_col,
                1,
                cv2.LINE_AA,
            )

        # 2. 绘制 RGB-D 深度图检测到的未知压盖/遮挡几何体
        for occ in occluders:
            pts = np.round(np.asarray(occ["obb_points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(vis, [pts], True, (220, 40, 220), 2)
            cx, cy = int(round(occ["center_uv"][0])), int(round(occ["center_uv"][1]))
            img_yaw = float(occ["image_yaw_rad"])
            dx = int(round(20 * math.cos(img_yaw)))
            dy = int(round(20 * math.sin(img_yaw)))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (255, 220, 0), 2)
            cv2.putText(
                vis,
                f"OCC z={occ['top_z_m']*1000:.0f}mm",
                (max(4, cx - 34), max(16, cy - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 60, 235),
                1,
                cv2.LINE_AA,
            )

        self.all_det_pub.publish(
            String(
                data=json.dumps(
                    {
                        "infer_ms": round(res.inference_ms, 2),
                        "has_depth": bool(has_depth),
                        "detections": all_items,
                        "occluders": occluders,
                    },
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
