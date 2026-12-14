"""V2.0 中文自然语言终端指挥节点（nl_command_node）。

在终端里直接打中文指挥 Gazebo 3D 六轴机械臂（例如：“先把红方块抓到左边，再把绿零件盒放到右边”）：
- 自动调用 V2.0 `TaskCommandPlanner`（配置了 LLM_API_KEY 则调大模型，未配置自动用本地多步解析器）；
- 将拆解后的多步任务依次发送给 ROS 2 Action `/grasp/pick_and_place`，并实时打印每一步执行进度反馈！
"""

from __future__ import annotations

import subprocess

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from arm_vision_grasp_interfaces.action import PickAndPlace

from .path_utils import ensure_project_on_path


class NaturalLanguageCommandNode(Node):
    def __init__(self) -> None:
        super().__init__("nl_command_node")
        self.declare_parameter("project_root", "")
        ensure_project_on_path(str(self.get_parameter("project_root").value))

        from src.task_planner import TaskCommandPlanner

        self.planner = TaskCommandPlanner()
        self.client = ActionClient(self, PickAndPlace, "/grasp/pick_and_place")

    def execute_step(self, target_class: str, sort_zone: str) -> bool:
        if not self.client.wait_for_server(timeout_sec=5.0):
            print("❌ 无法连接到 /grasp/pick_and_place，请先启动 gazebo_grasp_sim.launch.py！")
            return False

        goal = PickAndPlace.Goal()
        goal.target_class = target_class
        goal.sort_zone = sort_zone

        send_future = self.client.send_goal_async(
            goal,
            feedback_callback=lambda msg: print(
                f"   [{msg.feedback.stage:11s} {msg.feedback.progress_pct:4.0f}%] {msg.feedback.detail}"
            ),
        )
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if not goal_handle or not goal_handle.accepted:
            print("❌ Action 目标未获接受！")
            return False

        res_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future)
        res = res_future.result().result
        icon = "✅" if res.success else "⚠️"
        print(f"{icon} 子任务结束 [{res.status_code}]：{res.message}")
        return bool(res.success)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NaturalLanguageCommandNode()

    print("\n" + "=" * 72)
    print("🧠 V2.1 中文自然语言机械臂指挥台（支持 RGB-D 自动掀盖清障 + Gazebo 6-DOF）")
    print("   真实桌面示例：先把遥控器放到左边，再把茶包放到右边，然后把茶包拿出来")
    print("   遮挡场景生成：输入 occlude (随机全压/半压几何体) | occlude full (必含全压) | occlude half (半压)")
    print("   常规场景重置：输入 random 刷新无遮挡桌面 4 件套 | 输入 q 退出")
    print("=" * 72)

    try:
        while rclpy.ok():
            text = input("\n💬 请输入指令 > ").strip()
            if not text:
                continue
            low = text.lower()
            if low in {"q", "quit", "exit"}:
                break
            if low in {"random", "reset", "随机"}:
                subprocess.run(
                    ["ros2", "run", "arm_vision_grasp_ros2", "spawn_random_scene", "--mode", "real_desk", "--reset"],
                    check=False,
                )
                continue
            if low.startswith("occlude") or text in {"遮挡", "堆叠", "全压", "半压"}:
                occ_mode = "random"
                if "full" in low or text == "全压":
                    occ_mode = "full"
                elif "half" in low or text == "半压":
                    occ_mode = "half"
                subprocess.run(
                    [
                        "ros2",
                        "run",
                        "arm_vision_grasp_ros2",
                        "spawn_random_scene",
                        "--mode",
                        "real_desk",
                        "--reset",
                        "--occlude",
                        "--occlude-mode",
                        occ_mode,
                    ],
                    check=False,
                )
                continue
            try:
                steps = node.planner.plan(text)
            except ValueError as exc:
                print(f"⚠️ {exc}")
                continue

            print(f"📋 任务编排器（{steps[0].planner_source}）已拆解为 {len(steps)} 步原子抓取：")
            for idx, st in enumerate(steps, 1):
                print(f"\n▶ 执行第 {idx}/{len(steps)} 步：{st.target_class} -> {st.sort_zone} 分拣区")
                node.execute_step(st.target_class, st.sort_zone)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        print("\n👋 已退出中文指挥台。")
        node.destroy_node()
        rclpy.shutdown()
