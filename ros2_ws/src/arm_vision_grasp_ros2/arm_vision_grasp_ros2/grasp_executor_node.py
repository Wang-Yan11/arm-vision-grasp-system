"""ROS 2 节点 3：机械臂抓取执行与安全路由节点（grasp_executor_node）。

作用（大白话）：
1. 订阅 `/vision/target_pose` 和 `/vision/detection_meta`，随时掌握目标最新坐标与置信度；
2. 对外提供标准 ROS 2 Service `/grasp/execute_pick`（std_srvs/Trigger）：
   在终端敲一行 `ros2 service call /grasp/execute_pick std_srvs/srv/Trigger "{}"` 即可触发一次抓取！
3. 抓取前自动走你亲手写的【置信度三段路由】+【SafeArmWrapper 工作空间防撞软限位】，并向 `/grasp/status` 汇报结果！
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger


def _ensure_project_on_path(param_root: str) -> Path:
    if param_root:
        root = Path(param_root).resolve()
    else:
        cur = Path(__file__).resolve()
        root = next((p for p in cur.parents if (p / "configs" / "sim_v1.yaml").exists()), Path.cwd())
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class GraspExecutorNode(Node):
    def __init__(self) -> None:
        super().__init__("grasp_executor_node")
        self.declare_parameter("high_conf_thresh", 0.75)
        self.declare_parameter("low_conf_thresh", 0.40)
        self.declare_parameter("project_root", "")

        self.high_th = float(self.get_parameter("high_conf_thresh").value)
        self.low_th = float(self.get_parameter("low_conf_thresh").value)
        root = _ensure_project_on_path(str(self.get_parameter("project_root").value))

        from src.arm_interface import SafeArmWrapper, SimArm
        from src.config_loader import load_and_validate_config

        cfg = load_and_validate_config(root / "configs" / "sim_v1.yaml")
        self.safe_arm = SafeArmWrapper(SimArm(float(cfg["arm"]["speed_ratio"])), cfg["arm"]["workspace_bounds_m"])
        self.safe_arm.home()

        self.latest_pose: tuple[float, float, float] | None = None
        self.latest_conf: float = 0.0

        self.create_subscription(PointStamped, "/vision/target_pose", self._on_pose, 10)
        self.create_subscription(String, "/vision/detection_meta", self._on_meta, 10)
        self.status_pub = self.create_publisher(String, "/grasp/status", 10)
        self.srv = self.create_service(Trigger, "/grasp/execute_pick", self._on_trigger_pick)
        self.get_logger().info("🤖 机械臂执行节点已就绪！等待 /grasp/execute_pick 服务调用...")

    def _on_pose(self, msg: PointStamped) -> None:
        self.latest_pose = (msg.point.x, msg.point.y, msg.point.z)

    def _on_meta(self, msg: String) -> None:
        data = json.loads(msg.data)
        self.latest_conf = float(data.get("conf", 0.0))

    def _on_trigger_pick(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        from src.arm_interface import WorkspaceLimitError
        from src.atomic_skills import pick_object_from_table, place_object_to_sort_zone, route_by_confidence

        if self.latest_pose is None:
            response.success = False
            response.message = "尚未收到视觉目标坐标 /vision/target_pose，拒绝盲抓！"
            self.status_pub.publish(String(data=response.message))
            return response

        route = route_by_confidence(self.latest_conf, self.low_th, self.high_th)
        if route != "AUTO_GRASP":
            response.success = False
            response.message = f"置信度 {self.latest_conf:.2f} 触发路由 {route}，未执行自动抓取！"
            self.status_pub.publish(String(data=response.message))
            return response

        try:
            pick_res = pick_object_from_table(self.safe_arm, self.latest_pose)
            place_res = place_object_to_sort_zone(self.safe_arm)
            response.success = pick_res.success and place_res.success
            response.message = f"ROS 2 安全抓放完成！坐标={self.latest_pose}, 置信度={self.latest_conf:.2f}"
        except WorkspaceLimitError as exc:
            response.success = False
            response.message = f"工作空间安全限位拦截：{exc}"

        self.status_pub.publish(String(data=response.message))
        self.get_logger().info(response.message)
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspExecutorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
