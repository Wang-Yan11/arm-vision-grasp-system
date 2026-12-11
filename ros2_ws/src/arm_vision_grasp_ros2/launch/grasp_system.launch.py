"""一键启动 ROS 2 Jazzy 视觉抓取全家桶（3 个节点 + 注入 ros2_params.yaml）。"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("arm_vision_grasp_ros2")
    params_file = os.path.join(pkg_share, "config", "ros2_params.yaml")

    return LaunchDescription(
        [
            Node(
                package="arm_vision_grasp_ros2",
                executable="camera_sim_node",
                name="camera_sim_node",
                parameters=[params_file],
                output="screen",
            ),
            Node(
                package="arm_vision_grasp_ros2",
                executable="vision_detector_node",
                name="vision_detector_node",
                parameters=[params_file],
                output="screen",
            ),
            Node(
                package="arm_vision_grasp_ros2",
                executable="grasp_executor_node",
                name="grasp_executor_node",
                parameters=[params_file],
                output="screen",
            ),
        ]
    )
