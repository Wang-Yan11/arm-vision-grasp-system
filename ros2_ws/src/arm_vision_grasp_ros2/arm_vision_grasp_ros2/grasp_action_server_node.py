"""V2.0 ROS 2 核心执行节点：6-DOF 机械臂抓取 Action 服务器 + 实时键盘遥操作接收端（零仿真真值依赖版）。

核心工程亮点（100% 真机同构闭环）：
1. 提供标准 ROS 2 Action `/grasp/pick_and_place`（PickAndPlace.action），支持实时进度反馈与中途取消（Cancel）；
2. 采用 ReentrantCallbackGroup + MultiThreadedExecutor，确保轨迹执行期间持续刷新视觉与关节状态回调；
3. 复用主工程 `Kinematics6DOF` + 五次多项式平滑插值 + 工作空间安全软限位 + 置信度三段路由；
4. 彻底剥离对 Gazebo `/model/*/pose` 上帝视角真值的依赖，改用双传感器真机同构闭环：
   - 抓起与搬运防滑落校验：基于 `/joint_states` 双指关节反馈宽度（力控闭合未合拢到底 = 稳固夹住工件，合拢到底 = 抓空/滑脱）；
   - 放后入框闭环校验：机械臂退回无遮挡 HOME 位姿后，由俯拍相机 `/vision/all_detections` 二次视觉检测目标新坐标是否落入分拣框内，未进框自动触发行为树重抓调整！
5. 同时监听 `/arm/teleop_pose_cmd` 与 `/arm/teleop_gripper_cmd`，支持键盘实时点动 6-DOF 机械臂。
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any

import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from arm_vision_grasp_interfaces.action import PickAndPlace

from .path_utils import ensure_project_on_path

JOINT_NAMES = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")
HOME_POSE = (0.20, 0.00, 0.24, 0.0)


class GraspActionServerNode(Node):
    def __init__(self) -> None:
        super().__init__("grasp_action_server_node")
        self.declare_parameter("project_root", "")
        self.declare_parameter("high_conf_thresh", 0.75)
        self.declare_parameter("low_conf_thresh", 0.40)
        self.declare_parameter("max_retries", 3)
        self.declare_parameter("grasp_z_m", 0.022)
        self.declare_parameter("approach_z_m", 0.165)
        self.declare_parameter("min_hold_finger_q_m", 0.0085)
        self.declare_parameter("sort_verify_half_x_m", 0.105)
        self.declare_parameter("sort_verify_half_y_m", 0.090)
        self.declare_parameter("post_place_vision_wait_s", 3.2)

        root = ensure_project_on_path(str(self.get_parameter("project_root").value))
        self.high_th = float(self.get_parameter("high_conf_thresh").value)
        self.low_th = float(self.get_parameter("low_conf_thresh").value)
        self.max_retries = int(self.get_parameter("max_retries").value)
        self.grasp_z_m = float(self.get_parameter("grasp_z_m").value)
        self.approach_z_m = float(self.get_parameter("approach_z_m").value)
        self.min_hold_finger_q_m = float(self.get_parameter("min_hold_finger_q_m").value)
        self.sort_verify_half_x_m = float(self.get_parameter("sort_verify_half_x_m").value)
        self.sort_verify_half_y_m = float(self.get_parameter("sort_verify_half_y_m").value)
        self.post_place_vision_wait_s = float(self.get_parameter("post_place_vision_wait_s").value)

        from src.atomic_skills import route_by_confidence
        from src.behavior_tree import ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator
        from src.config_loader import load_and_validate_config
        from src.grasp_feedback_verifier import (
            GRIPPER_CLOSE_CMD_M,
            GRIPPER_OPEN_M,
            VisualSortBoxCheck,
            verify_gripper_holding,
            verify_visual_in_sort_zone,
        )
        from src.kinematics_6dof import IKNoSolutionError, Kinematics6DOF, generate_quintic_trajectory
        from src.task_planner import SORT_ZONES_M

        self._cfg = load_and_validate_config(root / "configs" / "sim_v1.yaml")
        self._bounds = self._cfg["arm"]["workspace_bounds_m"]
        self._route_fn = route_by_confidence
        self._bt_classes = (ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator)
        self._gripper_open_m = GRIPPER_OPEN_M
        self._gripper_close_cmd_m = GRIPPER_CLOSE_CMD_M
        self._visual_check_cls = VisualSortBoxCheck
        self._verify_holding_fn = verify_gripper_holding
        self._verify_sort_fn = verify_visual_in_sort_zone
        self._ik_err_cls = IKNoSolutionError
        self._quintic_fn = generate_quintic_trajectory
        self._sort_zones = SORT_ZONES_M
        self.kin = Kinematics6DOF()

        self._lock = threading.Lock()
        self._action_busy = False
        self._current_q = self.kin.inverse_kinematics(*HOME_POSE).joint_angles_rad
        self._current_finger_l = self._gripper_open_m
        self._current_finger_r = self._gripper_open_m
        self._current_finger_w = self._gripper_open_m
        self._current_xyz = np.array(HOME_POSE[:3], dtype=np.float64)
        self._latest_detections: list[dict[str, Any]] = []
        self._latest_det_stamp: float = 0.0
        self._zone_place_count: dict[str, int] = {"left": 0, "right": 0, "center": 0}

        self._cb_group = ReentrantCallbackGroup()

        # 6 轴位置控制 + 双指力限幅位置控制发布者
        self.joint_pubs = [
            self.create_publisher(Float64, f"/arm/joint_{i}/cmd_pos", 10) for i in range(1, 7)
        ]
        self.finger_l_pub = self.create_publisher(Float64, "/arm/finger_left/cmd_pos", 10)
        self.finger_r_pub = self.create_publisher(Float64, "/arm/finger_right/cmd_pos", 10)
        self.status_pub = self.create_publisher(String, "/grasp/status", 10)

        # 仅订阅真机同样具备的传感器话题：关节编码器状态 (/joint_states) + 俯拍相机视觉检测 (/vision/all_detections)
        self.create_subscription(
            JointState, "/joint_states", self._on_joint_states, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            String, "/vision/all_detections", self._on_all_detections, 10, callback_group=self._cb_group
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
        self.get_logger().info(
            "🤖 V2.0 6-DOF 抓取 Action 服务器已就绪（夹爪宽度反馈 + 俯拍视觉入框闭环，零仿真真值依赖）：/grasp/pick_and_place"
        )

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
                    fl = float(name_map["finger_left_joint"])
                    fr = float(name_map["finger_right_joint"])
                    self._current_finger_l = fl
                    self._current_finger_r = fr
                    self._current_finger_w = 0.5 * (fl + fr)

    def _on_all_detections(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            with self._lock:
                self._latest_detections = list(payload.get("detections", []))
                self._latest_det_stamp = time.monotonic()
        except Exception:
            pass

    def _on_goal(self, goal_request: PickAndPlace.Goal) -> GoalResponse:
        if self._action_busy:
            self.get_logger().warn("⚠️ 当前已有抓取任务正在运行，拒绝新的并发 Action 请求！")
            return GoalResponse.REJECT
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

        # 闭环到位确认：同时监测末端 FK 距离与关节稳态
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

    # ------------------------------------------------------------------ 真机同构传感器闭环校验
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

    def _query_target(self, target_class: str, wait_sec: float = 2.0, min_stamp: float = 0.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            with self._lock:
                is_after = self._latest_det_stamp > min_stamp
                fresh = (time.monotonic() - self._latest_det_stamp) < 1.8
                matched = [d for d in self._latest_detections if d.get("class_name") == target_class]
            if is_after and fresh and matched:
                return max(matched, key=lambda d: float(d.get("conf", 0.0)))
            time.sleep(0.1)
        return None

    def _check_gripper_holding(self):
        """基于 /joint_states 夹爪双指反馈宽度检验是否稳固夹住物体（未合拢到底 = 夹住物体）。"""
        with self._lock:
            fl = float(self._current_finger_l)
            fr = float(self._current_finger_r)
        return self._verify_holding_fn(fl, fr, min_hold_q_m=self.min_hold_finger_q_m)

    def _verify_sort_box_by_camera(
        self,
        target_class: str,
        sort_x: float,
        sort_y: float,
        after_stamp: float,
        goal_handle=None,
    ):
        """机械臂归位避让遮挡后，通过俯拍相机最新视觉帧检验目标新坐标是否位于分拣框内。"""
        min_verify_conf = max(0.25, self.low_th * 0.8)
        deadline = time.monotonic() + self.post_place_vision_wait_s
        last_eval_stamp = 0.0
        outside_frames = 0
        last_check = None

        while time.monotonic() < deadline:
            if goal_handle is not None and goal_handle.is_cancel_requested:
                return self._visual_check_cls(False, False, None, 0.0, None, "CANCELED")

            with self._lock:
                stamp = self._latest_det_stamp
                dets = list(self._latest_detections)

            if stamp <= after_stamp or stamp == last_eval_stamp:
                time.sleep(0.10)
                continue

            last_eval_stamp = stamp
            chk = self._verify_sort_fn(
                dets,
                target_class=target_class,
                sort_center_xy_m=(sort_x, sort_y),
                min_conf=min_verify_conf,
                half_x_m=self.sort_verify_half_x_m,
                half_y_m=self.sort_verify_half_y_m,
            )
            last_check = chk
            if chk.in_box:
                return chk
            if chk.detected:
                outside_frames += 1
                # 连续 2 帧独立新画面均确认目标落于框外，立刻返回失败触发重抓
                if outside_frames >= 2:
                    return chk
            time.sleep(0.10)

        if last_check is not None:
            return last_check
        return self._visual_check_cls(
            in_box=False,
            detected=False,
            observed_xy_m=None,
            observed_conf=0.0,
            offset_mm=None,
            reason=f"等待俯拍相机刷新超时（>{self.post_place_vision_wait_s:.1f}s），未能完成视觉入框复验",
        )

    # ------------------------------------------------------------------ Action 主循环
    def _execute_pick_and_place(self, goal_handle) -> PickAndPlace.Result:
        """通过主工程标准行为树引擎 (Timeout -> Retry -> Sequence + Fallback) 执行闭环抓取。"""
        ActionLeaf, Blackboard, Fallback, RetryDecorator, Sequence, Status, TimeoutDecorator = self._bt_classes
        target_class = goal_handle.request.target_class or "red_block"
        sort_zone = goal_handle.request.sort_zone or "left"
        sort_x, sort_y, _ = self._sort_zones.get(sort_zone, self._sort_zones["left"])
        task_timeout_s = max(float(self._cfg["decision"]["task_timeout_sec"]) * self.max_retries, 75.0)

        bb = Blackboard(
            {
                "target_class": target_class,
                "sort_zone": sort_zone,
                "final_status": "FAILED_ESCALATED_TO_HUMAN",
                "lifted_height_m": 0.0,
                "grip_gap_mm": 0.0,
                "message": f"已重试 {self.max_retries} 次仍未完成 {target_class} 抓放闭环，机械臂已安全归位！",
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
            self._publish_feedback(
                goal_handle, "DETECTING", 10.0, f"第 {attempt}/{self.max_retries} 次尝试：归位观察桌面 {target_class}"
            )
            self._set_gripper(self._gripper_open_m, settle_sec=0.25)
            _, msg = self._move_smooth_to(*HOME_POSE, duration_s=0.9, goal_handle=goal_handle)
            if msg == "CANCELED":
                b.set("final_status", "CANCELED")
                b.set("message", "归位阶段任务已取消")
                b.set("abort_retry", True)
                return Status.FAILURE
            time.sleep(0.15)
            obs_after = time.monotonic() if attempt > 1 else 0.0
            det = self._query_target(target_class, wait_sec=2.8, min_stamp=obs_after)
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

            self._publish_feedback(goal_handle, "GRASPING", 55.0, f"缓降至 Z={self.grasp_z_m:.3f}m 并执行力限幅柔顺闭合")
            ok, msg = self._move_smooth_to(tx, ty, self.grasp_z_m, yaw_rad, duration_s=1.0, goal_handle=goal_handle)
            if not ok:
                b.set("final_status", "CANCELED" if msg == "CANCELED" else "SAFETY_BLOCKED")
                b.set("message", msg)
                b.set("abort_retry", True)
                return Status.FAILURE
            self._set_gripper(self._gripper_close_cmd_m, settle_sec=0.65, gentle_steps=1)

            self._publish_feedback(goal_handle, "LIFTING", 72.0, "垂直抬升并基于夹爪关节反馈宽度检验夹持状态")
            ok, msg = self._move_smooth_to(tx, ty, self.approach_z_m, yaw_rad, duration_s=1.1, goal_handle=goal_handle)
            if not ok:
                self._set_gripper(self._gripper_open_m, settle_sec=0.2)
                b.set("final_status", "CANCELED")
                b.set("message", "抬升阶段任务已取消")
                b.set("abort_retry", True)
                return Status.FAILURE

            hold_chk = self._check_gripper_holding()
            if not hold_chk.holding:
                b.set("lifted_height_m", 0.0)
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    40.0,
                    f"{hold_chk.reason} -> 触发行为树 Fallback 自救！",
                )
                return Status.FAILURE

            with self._lock:
                ee_z = float(self._current_xyz[2])
            b.set("lifted_height_m", max(0.0, ee_z))
            b.set("grip_gap_mm", hold_chk.inner_gap_mm)
            return Status.SUCCESS

        def _act_fallback_release(b: Any) -> Any:
            if not b.get("abort_retry", False):
                self._set_gripper(self._gripper_open_m, settle_sec=0.25)
            return Status.FAILURE  # 交由外层 RetryDecorator 触发下一轮重拍重抓

        def _act_place_and_home(b: Any) -> Any:
            slot_idx = self._zone_place_count.get(sort_zone, 0) % 3
            dx_slot = (0.0, -0.032, 0.032)[slot_idx]
            px_drop = max(0.16, min(0.30, sort_x + dx_slot))
            place_z_m = max(0.022, self.grasp_z_m + 0.001)
            place_yaw = float(b.get("grasp_yaw_rad", 0.0))

            # 搬运前基于夹爪宽度反馈复核是否滑脱
            pre_hold = self._check_gripper_holding()
            if not pre_hold.holding:
                b.set("lifted_height_m", 0.0)
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    80.0,
                    f"搬运前检测到工件滑脱（{pre_hold.reason}），触发行为树重新定位补抓！",
                )
                self._set_gripper(self._gripper_open_m, settle_sec=0.2)
                return Status.FAILURE

            self._publish_feedback(
                goal_handle,
                "PLACING",
                84.0,
                f"平顺运送至 {sort_zone} 分拣框 ({px_drop:.2f}, {sort_y:+.2f})，夹持内距={pre_hold.inner_gap_mm:.1f}mm",
            )
            ok, msg = self._move_smooth_to(
                px_drop, sort_y, self.approach_z_m, place_yaw, duration_s=2.0, goal_handle=goal_handle
            )
            if not ok:
                if msg == "CANCELED":
                    b.set("final_status", "CANCELED")
                    b.set("message", "水平搬运阶段任务已取消")
                    b.set("abort_retry", True)
                return Status.FAILURE

            # 到达分拣区上方准备下探前，再次复核夹爪是否因途中滑落而合拢到底
            transit_hold = self._check_gripper_holding()
            if not transit_hold.holding:
                b.set("lifted_height_m", 0.0)
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    86.0,
                    f"搬运途中检测到工件滑落（{transit_hold.reason}），停止空放并触发重拍补抓！",
                )
                self._set_gripper(self._gripper_open_m, settle_sec=0.2)
                return Status.FAILURE

            self._move_smooth_to(px_drop, sort_y, place_z_m, place_yaw, duration_s=1.4, goal_handle=goal_handle)
            time.sleep(0.15)
            self._set_gripper(self._gripper_open_m, settle_sec=0.35, gentle_steps=2)
            self._move_smooth_to(px_drop, sort_y, self.approach_z_m, place_yaw, duration_s=0.9, goal_handle=goal_handle)

            # 先退回安全无遮挡 HOME 位姿，再执行俯拍相机二次视觉入框闭环校验
            self._publish_feedback(
                goal_handle, "HOMING", 92.0, "退回无遮挡 Home 观察位，执行俯拍相机二次视觉入框复验"
            )
            ok_home, msg_home = self._move_smooth_to(*HOME_POSE, duration_s=1.0, goal_handle=goal_handle)
            if not ok_home and msg_home == "CANCELED":
                b.set("final_status", "CANCELED")
                b.set("message", "归位视觉复验前任务已取消")
                b.set("abort_retry", True)
                return Status.FAILURE

            time.sleep(0.20)  # 排空机械臂移动期间在推理管道中的残影旧帧
            obs_after = time.monotonic()
            vis_chk = self._verify_sort_box_by_camera(
                target_class=target_class,
                sort_x=sort_x,
                sort_y=sort_y,
                after_stamp=obs_after,
                goal_handle=goal_handle,
            )
            if vis_chk.reason == "CANCELED":
                b.set("final_status", "CANCELED")
                b.set("message", "视觉入框校验阶段任务已取消")
                b.set("abort_retry", True)
                return Status.FAILURE

            if not vis_chk.in_box:
                self._publish_feedback(
                    goal_handle,
                    "RECOVERING",
                    94.0,
                    f"{vis_chk.reason} -> 触发行为树自动重抓入框！",
                )
                return Status.FAILURE

            self._zone_place_count[sort_zone] = self._zone_place_count.get(sort_zone, 0) + 1
            attempt = int(b.get("attempt", 1))
            grip_gap = float(b.get("grip_gap_mm", 0.0))
            b.set("final_status", "SUCCESS_WITH_RECOVERY" if attempt > 1 else "SUCCESS")
            b.set(
                "message",
                f"抓放与俯拍视觉入框校验通过！目标={target_class} -> {sort_zone} | "
                f"夹爪反馈内距={grip_gap:.1f}mm | 视觉落点偏差={vis_chk.offset_mm:.1f}mm | 尝试 {attempt} 次",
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
                                ActionLeaf("PickAndVerifyGripperWidth", _act_pick_and_verify),
                                ActionLeaf("ReleaseForRetry", _act_fallback_release),
                            ],
                        ),
                        ActionLeaf("PlaceHomeAndVerifyVision", _act_place_and_home),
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
                self._set_gripper(self._gripper_open_m, settle_sec=0.2)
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
