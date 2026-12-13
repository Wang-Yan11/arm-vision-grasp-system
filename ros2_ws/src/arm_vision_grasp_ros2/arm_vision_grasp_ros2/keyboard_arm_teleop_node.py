"""V2.0 键盘实时遥操作 6-DOF 机械臂节点（keyboard_arm_teleop_node）。

支持在 Ubuntu 终端免回车实时点动 Gazebo 六轴机械臂 + 一键触发自主抓取 Action：
  w / s : X 前进 / 后退 (±15 mm)
  a / d : Y 向左 / 向右 (±15 mm)
  q / e : Z 上升 / 下降 (±15 mm)
  j / l : 夹爪偏航角旋转 (±10°)
  空格  : 切换双指夹爪 张开 / 闭合
  h     : 一键回到安全 Home
  1~4   : 一键自动抓取 red_block / blue_cylinder / green_bolt_box / yellow_cap 到左侧分拣区
  r     : 重新随机生成桌面 3D 工件布局
  x / Ctrl+C : 退出遥操作
"""

from __future__ import annotations

import math
import select
import subprocess
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray

from arm_vision_grasp_interfaces.action import PickAndPlace

STEP_M = 0.015
YAW_STEP_RAD = math.radians(10.0)
GRIPPER_OPEN = 0.038
GRIPPER_CLOSE = 0.011

BANNER = """
====================================================================
🎮 V2.0 六轴机械臂 Gazebo 键盘实时控制面板
--------------------------------------------------------------------
  [w/s] 前/后 (±15mm)   [a/d] 左/右 (±15mm)   [q/e] 上/下 (±15mm)
  [j/l] 夹爪旋转 (±10°) [Space] 夹爪开/合     [h] 回到安全 Home
  [1] 自主抓红方块  [2] 自主抓蓝圆柱  [3] 自主抓绿零件盒  [4] 自主抓黄瓶盖
  [r] 刷一局新随机 3D 桌面    [x / Ctrl+C] 退出
====================================================================
"""


class KeyboardArmTeleopNode(Node):
    def __init__(self) -> None:
        super().__init__("keyboard_arm_teleop_node")
        self.x, self.y, self.z, self.yaw = 0.20, 0.00, 0.24, 0.0
        self.gripper_open = True

        self.pose_pub = self.create_publisher(Float64MultiArray, "/arm/teleop_pose_cmd", 10)
        self.grip_pub = self.create_publisher(Float64, "/arm/teleop_gripper_cmd", 10)
        self.action_client = ActionClient(self, PickAndPlace, "/grasp/pick_and_place")

    def publish_pose(self) -> None:
        self.x = max(0.10, min(0.45, self.x))
        self.y = max(-0.25, min(0.25, self.y))
        self.z = max(0.025, min(0.35, self.z))
        msg = Float64MultiArray(data=[self.x, self.y, self.z, self.yaw])
        self.pose_pub.publish(msg)
        print(
            f"\r🎯 目标位姿: X={self.x:.3f}m  Y={self.y:+.3f}m  Z={self.z:.3f}m  "
            f"Yaw={math.degrees(self.yaw):+5.1f}° | 夹爪={'张开' if self.gripper_open else '闭合'}   ",
            end="",
            flush=True,
        )

    def toggle_gripper(self) -> None:
        self.gripper_open = not self.gripper_open
        self.grip_pub.publish(Float64(data=GRIPPER_OPEN if self.gripper_open else GRIPPER_CLOSE))
        self.publish_pose()

    def trigger_auto_grasp(self, target_class: str) -> None:
        print(f"\n🤖 发送自主抓取 Action 请求：{target_class} -> left ...")
        if not self.action_client.wait_for_server(timeout_sec=3.0):
            print("⚠️ 未连接到 /grasp/pick_and_place Action 服务器！")
            return
        goal = PickAndPlace.Goal()
        goal.target_class = target_class
        goal.sort_zone = "left"
        future = self.action_client.send_goal_async(
            goal,
            feedback_callback=lambda fb: print(
                f"  ↳ [{fb.feedback.stage} {fb.feedback.progress_pct:4.0f}%] {fb.feedback.detail}"
            ),
        )
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            print("❌ Action 目标被拒绝！")
            return
        res_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future)
        res = res_future.result().result
        print(f"🏁 Action 结束 [{res.status_code}]：{res.message}")
        self.x, self.y, self.z, self.yaw = 0.20, 0.00, 0.24, 0.0
        self.publish_pose()


def main(args=None) -> None:
    import termios
    import tty

    rclpy.init(args=args)
    node = KeyboardArmTeleopNode()
    print(BANNER)
    node.publish_pose()

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    quick_targets = {"1": "red_block", "2": "blue_cylinder", "3": "green_bolt_box", "4": "yellow_cap"}

    try:
        tty.setraw(fd)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not rlist:
                continue
            ch = sys.stdin.read(1)
            if ch in ("\x03", "x", "X"):
                break
            elif ch == "w":
                node.x += STEP_M
                node.publish_pose()
            elif ch == "s":
                node.x -= STEP_M
                node.publish_pose()
            elif ch == "a":
                node.y -= STEP_M
                node.publish_pose()
            elif ch == "d":
                node.y += STEP_M
                node.publish_pose()
            elif ch == "q":
                node.z += STEP_M
                node.publish_pose()
            elif ch == "e":
                node.z -= STEP_M
                node.publish_pose()
            elif ch == "j":
                node.yaw += YAW_STEP_RAD
                node.publish_pose()
            elif ch == "l":
                node.yaw -= YAW_STEP_RAD
                node.publish_pose()
            elif ch == " ":
                node.toggle_gripper()
            elif ch == "h":
                node.x, node.y, node.z, node.yaw = 0.20, 0.00, 0.24, 0.0
                node.gripper_open = True
                node.grip_pub.publish(Float64(data=GRIPPER_OPEN))
                node.publish_pose()
            elif ch in quick_targets:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                node.trigger_auto_grasp(quick_targets[ch])
                tty.setraw(fd)
            elif ch == "r":
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                print("\n🎲 正在随机重置 Gazebo 3D 桌面工件布局...")
                subprocess.run(["ros2", "run", "arm_vision_grasp_ros2", "spawn_random_scene", "--reset"], check=False)
                tty.setraw(fd)
                node.publish_pose()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        print("\n👋 已退出键盘控制。")
        node.destroy_node()
        rclpy.shutdown()
