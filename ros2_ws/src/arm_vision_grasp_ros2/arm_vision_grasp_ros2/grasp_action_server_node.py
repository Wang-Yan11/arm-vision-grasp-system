"""V2.0 ROS 2 核心执行节点：6-DOF Gazebo 机械臂抓取 Action 服务器 + 实时键盘遥操作接收端。

核心工程亮点：
1. 提供标准 ROS 2 Action `/grasp/pick_and_place`（PickAndPlace.action），支持实时进度反馈与中途取消（Cancel）；
2. 采用 ReentrantCallbackGroup + MultiThreadedExecutor，确保轨迹执行期间持续刷新视觉、关节状态与 Gazebo 物理位姿；
3. 复用主工程 `Kinematics6DOF` + 五次多项式平滑插值 + `SafeArmWrapper` 工作空间安全软限位 + 置信度三段路由；
4. 通过 Gazebo `/world/desktop_grasp_world/dynamic_pose/info` 校验工件真实物理抬起高度 z：
   若抓空/滑落（z < 0.085m），自动触发退回重拍重算位姿重试（最多 max_retries 次）！
5. 同时监听 `/arm/teleop_pose_cmd` 与 `/arm/teleop_gripper_cmd`，支持键盘实时点动 6-DOF 机械臂！
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from arm_vision_grasp_interfaces.action import PickAndPlace

from .path_utils import ensure_project_on_path

JOINT_NAMES = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")
TRACKED_OBJECTS = (
    "red_block",
    "blue_cylinder",
    "green_bolt_box",
    "yellow_cap",
    "tea_pack",
    "earbud_case",
    "spray_bottle",
    "remote_control",
)
GRIPPER_OPEN_M = 0.038
GRIPPER_CLOSED_M = 0.017
# 按各工件真实短边宽度自适应夹爪闭合行程：每指仅压缩 ~1.5mm（避免 14mm 过压在 kp=1e5 下产生千牛级弹飞！）
# 内侧指面间距 = 2 * (0.008 + q - 0.006) = 2 * (q + 0.002)
OBJECT_GRIP_POS_M: dict[str, float] = {
    "tea_pack": 0.0215,        # 短边 50mm -> 闭合内距 47mm（单侧柔压 1.5mm）
    "earbud_case": 0.0195,     # 短边 46mm -> 闭合内距 43mm
    "remote_control": 0.0195,  # 短边 46mm -> 闭合内距 43mm
    "spray_bottle": 0.0165,    # 直径 40mm -> 闭合内距 37mm
    "red_block": 0.0185,       # 边长 44mm -> 闭合内距 41mm
    "blue_cylinder": 0.0185,   # 直径 44mm -> 闭合内距 41mm
    "green_bolt_box": 0.0145,  # 短边 36mm -> 闭合内距 33mm
    "yellow_cap": 0.0175,      # 直径 42mm -> 闭合内距 39mm
}
HOME_POSE = (0.20, 0.00, 0.24, 0.0)
SORT_PAD_HALF_X_M = 0.095
SORT_PAD_HALF_Y_M = 0.075


class GraspActionServerNode(Node):
    def __init__(self) -> None:
        super().__init__("grasp_action_server_node")
        self.declare_parameter("project_root", "")
        self.declare_parameter("high_conf_thresh", 0.75)
        self.declare_parameter("low_conf_thresh", 0.40)
        self.declare_parameter("max_retries", 3)
        self.declare_parameter("grasp_z_m", 0.022)
        self.declare_parameter("approach_z_m", 0.165)

        root = ensure_project_on_path(str(self.get_parameter("project_root").value))
        self.high_th = float(self.get_parameter("high_conf_thresh").value)
        self.low_th = float(self.get_parameter("low_conf_thresh").value)
        self.max_retries = int(self.get_parameter("max_retries").value)
        self.grasp_z_m = float(self.get_parameter("grasp_z_m").value)
        self.approach_z_m = float(self.get_parameter("approach_z_m").value)

        from src.atomic_skills import route_by_confidence
        from src.behavior_tree import ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator
        from src.config_loader import load_and_validate_config
        from src.kinematics_6dof import IKNoSolutionError, Kinematics6DOF, generate_quintic_trajectory
        from src.task_planner import SORT_ZONES_M

        self._cfg = load_and_validate_config(root / "configs" / "sim_v1.yaml")
        self._bounds = self._cfg["arm"]["workspace_bounds_m"]
        self._route_fn = route_by_confidence
        self._bt_classes = (ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator)
        self._ik_err_cls = IKNoSolutionError
        self._quintic_fn = generate_quintic_trajectory
        self._sort_zones = SORT_ZONES_M
        self.kin = Kinematics6DOF()

        self._lock = threading.Lock()
        self._action_busy = False
        self._current_q = self.kin.inverse_kinematics(*HOME_POSE).joint_angles_rad
        self._current_finger_w = GRIPPER_OPEN_M
        self._current_xyz = np.array(HOME_POSE[:3], dtype=np.float64)
        self._latest_detections: list[dict[str, Any]] = []
        self._latest_det_stamp: float = 0.0
        self._world_object_z: dict[str, float] = {}
        self._world_object_pose: dict[str, tuple[float, float, float]] = {}
        self._zone_place_count: dict[str, int] = {"left": 0, "right": 0, "center": 0}

        self._cb_group = ReentrantCallbackGroup()

        # 6 轴 + 双指位置控制发布者（通过 ros_gz_bridge 驱动 Gazebo Harmonic 关节控制器）
        self.joint_pubs = [
            self.create_publisher(Float64, f"/arm/joint_{i}/cmd_pos", 10) for i in range(1, 7)
        ]
        self.finger_l_pub = self.create_publisher(Float64, "/arm/finger_left/cmd_pos", 10)
        self.finger_r_pub = self.create_publisher(Float64, "/arm/finger_right/cmd_pos", 10)
        self.status_pub = self.create_publisher(String, "/grasp/status", 10)

        # 订阅实时关节状态、视觉全部检测结果、Gazebo 动态物体真实 3D 位姿、以及键盘遥操作指令
        self.create_subscription(
            JointState, "/joint_states", self._on_joint_states, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            String, "/vision/all_detections", self._on_all_detections, 10, callback_group=self._cb_group
        )
        for obj_name in TRACKED_OBJECTS:
            self.create_subscription(
                Pose,
                f"/model/{obj_name}/pose",
                lambda msg, name=obj_name: self._on_object_pose(name, msg),
                10,
                callback_group=self._cb_group,
            )
        self.create_subscription(
            Float64MultiArray, "/arm/teleop_pose_cmd", self._on_teleop_pose, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            Float64, "/arm/teleop_gripper_cmd", self._on_teleop_gripper, 10, callback_group=self._cb_group
        )

        # 注册标准 ROS 2 Action Server
        self._action_server = ActionServer(
            self,
            PickAndPlace,
            "/grasp/pick_and_place",
            execute_callback=self._execute_pick_and_place,
            goal_callback=self._on_goal,
            cancel_callback=self._on_cancel,
            callback_group=self._cb_group,
        )
        self.get_logger().info("🤖 V2.0 6-DOF Gazebo 抓取 Action 服务器已就绪：/grasp/pick_and_place")

    # ------------------------------------------------------------------ 回调
    def _on_joint_states(self, msg: JointState) -> None:
        name_map = dict(zip(msg.name, msg.position))
        if all(j in name_map for j in JOINT_NAMES):
            q = np.array([name_map[j] for j in JOINT_NAMES], dtype=np.float64)
            t_ee, _ = self.kin.forward_kinematics(q)
            with self._lock:
                self._current_q = q
                self._current_xyz = t_ee[:3, 3].copy()
                if "finger_left_joint" in name_map and "finger_right_joint" in name_map:
                    self._current_finger_w = 0.5 * (
                        float(name_map["finger_left_joint"]) + float(name_map["finger_right_joint"])
                    )

    def _on_all_detections(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            with self._lock:
                self._latest_detections = list(payload.get("detections", []))
                self._latest_det_stamp = time.monotonic()
        except Exception:
            pass

    def _on_object_pose(self, obj_name: str, msg: Pose) -> None:
        with self._lock:
            px, py, pz = float(msg.position.x), float(msg.position.y), float(msg.position.z)
            self._world_object_z[obj_name] = pz
            self._world_object_pose[obj_name] = (px, py, pz)

    def _on_goal(self, goal_request: PickAndPlace.Goal) -> GoalResponse:
        self.get_logger().info(
            f"📨 收到抓取 Action 请求：target={goal_request.target_class} -> sort_zone={goal_request.sort_zone}"
        )
        return GoalResponse.ACCEPT

    def _on_cancel(self, goal_handle) -> CancelResponse:
        self.get_logger().warn("⚠️ 收到 Action 取消指令，机械臂将安全抬起中止！")
        return CancelResponse.ACCEPT

    # ------------------------------------------------------------------ 运动与安全
    def _check_workspace_bounds(self, x: float, y: float, z: float) -> str | None:
        b = self._bounds
        if not (b["x_min_m"] <= x <= b["x_max_m"]):
            return f"X={x:.3f}m 超出安全范围 [{b['x_min_m']}, {b['x_max_m']}]"
        if not (b["y_min_m"] <= y <= b["y_max_m"]):
            return f"Y={y:.3f}m 超出安全范围 [{b['y_min_m']}, {b['y_max_m']}]"
        if not (b["z_min_m"] <= z <= b["z_max_m"]):
            return f"Z={z:.3f}m 超出安全范围 [{b['z_min_m']}, {b['z_max_m']}]（防撞桌保护）"
        return None

    def _publish_joints(self, q: np.ndarray) -> None:
        for pub, val in zip(self.joint_pubs, q):
            pub.publish(Float64(data=float(val)))

    def _set_gripper(self, width_m: float, settle_sec: float = 0.55, gentle_steps: int = 1) -> None:
        target = max(0.0, min(0.042, float(width_m)))
        if gentle_steps > 1:
            with self._lock:
                start_w = float(self._current_finger_w)
            for k in range(1, gentle_steps + 1):
                w = start_w + (target - start_w) * (k / float(gentle_steps))
                self.finger_l_pub.publish(Float64(data=w))
                self.finger_r_pub.publish(Float64(data=w))
                time.sleep(0.10)
        else:
            self.finger_l_pub.publish(Float64(data=target))
            self.finger_r_pub.publish(Float64(data=target))
        if settle_sec > 0:
            time.sleep(settle_sec)

    def _move_smooth_to(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float = 0.0,
        duration_s: float = 1.2,
        goal_handle=None,
        settle_timeout_s: float = 3.2,
    ) -> tuple[bool, str]:
        err_msg = self._check_workspace_bounds(x, y, z)
        if err_msg is not None:
            return False, f"[安全急停] {err_msg}"

        try:
            ik = self.kin.inverse_kinematics(x, y, z, grasp_yaw_rad=yaw_rad)
        except self._ik_err_cls as exc:
            return False, f"[运动学无解] {exc}"

        with self._lock:
            q_start = self._current_q.copy()
        dt = 0.02  # 50 Hz 平滑轨迹插值发布
        _, traj_q = self._quintic_fn(q_start, ik.joint_angles_rad, duration_s=duration_s, dt=dt)

        for q_step in traj_q:
            if goal_handle is not None and goal_handle.is_cancel_requested:
                return False, "CANCELED"
            self._publish_joints(q_step)
            time.sleep(dt)

        # 闭环到位确认：同时监测末端 FK 距离与关节稳态，既防止低 RTF 提前松爪，又避免静摩擦稳态微差导致卡顿数秒！
        target_xyz = np.array([x, y, z], dtype=np.float64)
        settle_deadline = time.monotonic() + float(settle_timeout_s)
        prev_q: np.ndarray | None = None
        still_ticks = 0
        while time.monotonic() < settle_deadline:
            if goal_handle is not None and goal_handle.is_cancel_requested:
                return False, "CANCELED"
            self._publish_joints(ik.joint_angles_rad)
            with self._lock:
                cur_q = self._current_q.copy()
                cur_xyz = self._current_xyz.copy()
            err_max = float(np.max(np.abs(cur_q - ik.joint_angles_rad)))
            pos_err_m = float(np.linalg.norm(cur_xyz - target_xyz))
            if pos_err_m < 0.008 and err_max < 0.035:
                break
            if prev_q is not None and float(np.max(np.abs(cur_q - prev_q))) < 0.0025 and pos_err_m < 0.015:
                still_ticks += 1
                if still_ticks >= 3:
                    break
            else:
                still_ticks = 0
            prev_q = cur_q
            time.sleep(0.04)
        return True, "OK"

    # ------------------------------------------------------------------ 键盘遥操作
    def _on_teleop_pose(self, msg: Float64MultiArray) -> None:
        if self._action_busy or len(msg.data) < 4:
            return
        x, y, z, yaw = map(float, msg.data[:4])
        if self._check_workspace_bounds(x, y, z) is not None:
            self.get_logger().warn(f"🚧 遥操作坐标 ({x:.3f}, {y:.3f}, {z:.3f}) 触及工作空间软限位，已拦截！")
            return
        try:
            ik = self.kin.inverse_kinematics(x, y, z, grasp_yaw_rad=yaw)
            self._publish_joints(ik.joint_angles_rad)
        except self._ik_err_cls as exc:
            self.get_logger().warn(f"🚧 遥操作 IK 无解：{exc}")

    def _on_teleop_gripper(self, msg: Float64) -> None:
        if self._action_busy:
            return
        self._set_gripper(float(msg.data), settle_sec=0.0)

    # ------------------------------------------------------------------ Action 主循环
    def _publish_feedback(self, goal_handle, stage: str, progress: float, detail: str) -> None:
        with self._lock:
            xyz = self._current_xyz.copy()
        fb = PickAndPlace.Feedback()
        fb.stage = stage
        fb.progress_pct = float(progress)
        fb.current_x_m = float(xyz[0])
        fb.current_y_m = float(xyz[1])
        fb.current_z_m = float(xyz[2])
        fb.detail = detail
        goal_handle.publish_feedback(fb)
        self.status_pub.publish(String(data=f"[{stage} {progress:.0f}%] {detail}"))

    def _query_target(self, target_class: str, wait_sec: float = 2.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            with self._lock:
                fresh = (time.monotonic() - self._latest_det_stamp) < 1.5
                matched = [d for d in self._latest_detections if d.get("class_name") == target_class]
            if fresh and matched:
                return max(matched, key=lambda d: float(d.get("conf", 0.0)))
            time.sleep(0.1)
        return None

    def _read_object_pose(self, target_class: str) -> tuple[float, float, float] | None:
        with self._lock:
            if target_class in self._world_object_pose:
                return self._world_object_pose[target_class]
            for key, pose in self._world_object_pose.items():
                if target_class in key:
                    return pose
        return None

    def _read_object_height(self, target_class: str) -> float:
        pose = self._read_object_pose(target_class)
        return pose[2] if pose is not None else -1.0

    def _execute_pick_and_place(self, goal_handle) -> PickAndPlace.Result:
        """通过主工程标准行为树引擎 (Timeout -> Retry -> Sequence + Fallback) 执行 Gazebo 3D 抓取。"""
        ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator = self._bt_classes
        target_class = goal_handle.request.target_class or "red_block"
        sort_zone = goal_handle.request.sort_zone or "left"
        sort_x, sort_y, _ = self._sort_zones.get(sort_zone, self._sort_zones["left"])
        # Gazebo 物理抓取在录屏/低 RTF 下单次耗时约 15~25s，留足宽裕超时防止误杀
        task_timeout_s = max(float(self._cfg["decision"]["task_timeout_sec"]) * self.max_retries, 75.0)

        bb = Blackboard(
            {
                "target_class": target_class,
                "sort_zone": sort_zone,
                "final_status": "FAILED_ESCALATED_TO_HUMAN",
                "lifted_height_m": 0.0,
                "message": f"已重试 {self.max_retries} 次仍未稳固抓起 {target_class}，机械臂已安全归位！",
            },
            verbose=False,
        )

        def _check_cancel() -> bool:
            if goal_handle.is_cancel_requested:
                bb.set("final_status", "CANCELED")
                bb.set("message", "用户主动取消抓取任务")
                bb.set("abort_retry", True)
                return True
            return False

        def _act_home_and_detect(b: Any) -> Any:
            if _check_cancel():
                return Status.FAILURE
            attempt = int(b.get("attempt", 1))
            self._publish_feedback(goal_handle, "DETECTING", 10.0, f"第 {attempt}/{self.max_retries} 次尝试：归位观察桌面 {target_class}")
            self._set_gripper(GRIPPER_OPEN_M, settle_sec=0.25)
            _, msg = self._move_smooth_to(*HOME_POSE, duration_s=0.9, goal_handle=goal_handle)
            if msg == "CANCELED":
                b.set("final_status", "CANCELED")
                b.set("message", "归位阶段任务已取消")
                b.set("abort_retry", True)
                return Status.FAILURE
            det = self._query_target(target_class, wait_sec=2.5)
            if det is None:
                self._publish_feedback(goal_handle, "RECOVERING", 20.0, f"未在相机画面中发现 {target_class}，准备重试")
                return Status.FAILURE
            b.set("det", det)
            return Status.SUCCESS

        def _act_route(b: Any) -> Any:
            conf = float(b.get("det")["conf"])
            route = self._route_fn(conf, self.low_th, self.high_th)
            if route == "AUTO_GRASP":
                return Status.SUCCESS
            if route == "HUMAN_REVIEW":
                b.set("final_status", "SENT_TO_HUMAN_REVIEW")
                b.set("message", f"置信度 {conf:.2f} 落入中置信复核区间 [{self.low_th}, {self.high_th})，停止盲抓转人工！")
                b.set("abort_retry", True)
                return Status.FAILURE
            self._publish_feedback(goal_handle, "RECOVERING", 22.0, f"置信度 {conf:.2f} 过低，触发重拍重试")
            return Status.FAILURE

        def _act_pick_and_verify(b: Any) -> Any:
            det = b.get("det")
            tx, ty, _ = det["pose_m"]
            yaw_rad = float(det.get("yaw_rad", 0.0))
            b.set("grasp_yaw_rad", yaw_rad)
            conf = float(det["conf"])

            self._publish_feedback(
                goal_handle,
                "APPROACHING",
                35.0,
                f"锁定 {target_class} (conf={conf:.2f}) @ ({tx:.3f}, {ty:+.3f}), yaw={math.degrees(yaw_rad):+.1f}°",
            )
            ok, msg = self._move_smooth_to(tx, ty, self.approach_z_m, yaw_rad, duration_s=1.3, goal_handle=goal_handle)
            if not ok:
                b.set("final_status", "CANCELED" if msg == "CANCELED" else "SAFETY_BLOCKED")
                b.set("message", msg)
                b.set("abort_retry", True)
                return Status.FAILURE

            self._publish_feedback(goal_handle, "GRASPING", 55.0, f"缓降至 Z={self.grasp_z_m:.3f}m 并闭合夹爪")
            ok, msg = self._move_smooth_to(tx, ty, self.grasp_z_m, yaw_rad, duration_s=1.0, goal_handle=goal_handle)
            if not ok:
                b.set("final_status", "CANCELED" if msg == "CANCELED" else "SAFETY_BLOCKED")
                b.set("message", msg)
                b.set("abort_retry", True)
                return Status.FAILURE
            grip_pos = OBJECT_GRIP_POS_M.get(target_class, GRIPPER_CLOSED_M)
            self._set_gripper(grip_pos, settle_sec=0.65, gentle_steps=1)

            self._publish_feedback(goal_handle, "LIFTING", 72.0, "垂直抬升并检验物理夹持高度")
            ok, msg = self._move_smooth_to(tx, ty, self.approach_z_m, yaw_rad, duration_s=1.1, goal_handle=goal_handle)
            if not ok:
                self._set_gripper(GRIPPER_OPEN_M, settle_sec=0.2)
                b.set("final_status", "CANCELED")
                b.set("message", "抬升阶段任务已取消")
                b.set("abort_retry", True)
                return Status.FAILURE

            lifted_z = self._read_object_height(target_class)
            b.set("lifted_height_m", float(max(0.0, lifted_z)))
            if lifted_z >= 0.0 and lifted_z < 0.080:
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    40.0,
                    f"物理校验发现工件高度 z={lifted_z:.3f}m < 0.080m（滑落/抓空），触发行为树 Fallback 自救！",
                )
                return Status.FAILURE
            return Status.SUCCESS

        def _act_fallback_release(b: Any) -> Any:
            if not b.get("abort_retry", False):
                self._set_gripper(GRIPPER_OPEN_M, settle_sec=0.25)
            return Status.FAILURE  # 交由外层 RetryDecorator 触发下一轮重拍重抓

        def _act_place_and_home(b: Any) -> Any:
            slot_idx = self._zone_place_count.get(sort_zone, 0) % 3
            dx_slot = (0.0, -0.032, 0.032)[slot_idx]
            px_drop = max(0.16, min(0.30, sort_x + dx_slot))
            # 与抓取同一贴桌平面高度 (0.023m) 轻放，确保底面距桌面仅 1~2mm，彻底消除半空跌落！
            place_z_m = max(0.022, self.grasp_z_m + 0.001)
            # 保持抓取时的自然朝向平顺搬运（避免半空猛转手腕 108° 把长条遥控器甩脱！）
            place_yaw = float(b.get("grasp_yaw_rad", 0.0))
            self._publish_feedback(
                goal_handle,
                "PLACING",
                86.0,
                f"平顺运送至 {sort_zone} 分拣框中心 ({px_drop:.2f}, {sort_y:+.2f})，缓降至 Z={place_z_m:.3f}m 轻放",
            )
            # 搬运前先校验是否在途中滑落；放置抬起后再做「入框闭环检测」，没进框自动触发行为树补抓调整！
            mid_z = self._read_object_height(target_class)
            if mid_z >= 0.0 and mid_z < 0.075:
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    80.0,
                    f"搬运前检测到 {target_class} 已滑落（z={mid_z:.3f}m），触发行为树重新定位补抓！",
                )
                return Status.FAILURE

            # 放慢水平搬运速度 (2.0s) 大幅降低横向离心加速度，防止工件中途滑出双指
            self._move_smooth_to(px_drop, sort_y, self.approach_z_m, place_yaw, duration_s=2.0, goal_handle=goal_handle)
            transit_z = self._read_object_height(target_class)
            if transit_z >= 0.0 and transit_z < 0.075:
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    84.0,
                    f"搬运途中检测到 {target_class} 滑落（z={transit_z:.3f}m），停止空放并触发重拍补抓！",
                )
                self._set_gripper(GRIPPER_OPEN_M, settle_sec=0.2)
                return Status.FAILURE

            self._move_smooth_to(px_drop, sort_y, place_z_m, place_yaw, duration_s=1.4, goal_handle=goal_handle)
            time.sleep(0.15)  # 停稳后快速干净张爪并垂直抬起
            self._set_gripper(GRIPPER_OPEN_M, settle_sec=0.35, gentle_steps=2)
            self._move_smooth_to(px_drop, sort_y, self.approach_z_m, place_yaw, duration_s=0.9, goal_handle=goal_handle)

            # 放置后闭环入框校验（你提出的“检查框里物体，没放好自动重新调整”机制！）
            time.sleep(0.25)
            final_pose = self._read_object_pose(target_class)
            if final_pose is not None:
                fx, fy, fz = final_pose
                in_x = abs(fx - sort_x) <= SORT_PAD_HALF_X_M
                in_y = abs(fy - sort_y) <= SORT_PAD_HALF_Y_M
                on_table = fz < 0.065
                if not (in_x and in_y and on_table):
                    self._publish_feedback(
                        goal_handle,
                        "RECOVERING",
                        90.0,
                        f"放置入框校验未通过：{target_class} 实测落点 ({fx:.3f}, {fy:+.3f}) 偏离 {sort_zone} 框 ({sort_x:.2f}, {sort_y:+.2f})，触发行为树自动重抓入框！",
                    )
                    return Status.FAILURE

            self._zone_place_count[sort_zone] = self._zone_place_count.get(sort_zone, 0) + 1

            self._publish_feedback(goal_handle, "HOMING", 96.0, "放置入框校验通过，返回安全 Home 位姿")
            self._move_smooth_to(*HOME_POSE, duration_s=1.0, goal_handle=goal_handle)

            attempt = int(b.get("attempt", 1))
            b.set("final_status", "SUCCESS_WITH_RECOVERY" if attempt > 1 else "SUCCESS")
            b.set(
                "message",
                f"Gazebo 3D 抓取分拣完成并入框校验通过！目标={target_class} -> {sort_zone} | "
                f"实测抬升高度={float(b.get('lifted_height_m', 0.0)):.3f}m | 尝试 {attempt} 次",
            )
            return Status.SUCCESS

        bt_root = TimeoutDecorator(
            "GazeboGraspTimeout",
            RetryDecorator(
                "GazeboGraspRetry",
                Sequence(
                    "GazeboMainGraspSeq",
                    [
                        ActionLeaf("HomeAndDetect", _act_home_and_detect),
                        ActionLeaf("ConfidenceRouter", _act_route),
                        Fallback(
                            "PickOrFallbackRelease",
                            [
                                ActionLeaf("PickAndVerifyHeight", _act_pick_and_verify),
                                ActionLeaf("ReleaseForRetry", _act_fallback_release),
                            ],
                        ),
                        ActionLeaf("PlaceAndHome", _act_place_and_home),
                    ],
                ),
                max_attempts=self.max_retries,
            ),
            timeout_sec=task_timeout_s,
        )

        self._action_busy = True
        try:
            root_status = bt_root.tick(bb)
            result = PickAndPlace.Result()
            result.success = root_status == Status.SUCCESS
            result.status_code = str(bb.get("final_status"))
            result.message = str(bb.get("message"))
            result.lifted_height_m = float(bb.get("lifted_height_m", 0.0))
            result.attempts_used = int(bb.get("attempt", 1))

            if root_status == Status.SUCCESS:
                goal_handle.succeed()
                self._publish_feedback(goal_handle, "DONE", 100.0, result.message)
            else:
                self._set_gripper(GRIPPER_OPEN_M, settle_sec=0.2)
                self._move_smooth_to(*HOME_POSE, duration_s=0.9)
                if result.status_code == "CANCELED":
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
            return result
        finally:
            self._action_busy = False


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspActionServerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
